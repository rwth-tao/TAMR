import warnings
import sys
import os
import time
from pathlib import Path

# Navigate up to the parent directory of 'tamr'
tamr_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, tamr_parent_dir)

from tamr.maia_env_core import TAMREnv
import numpy as np
from einops import rearrange
import gym

# Navigate up to the reference to compute reward
ref_path = Path("data/cd_ref/cd_ref.npy")  # fallback; runs override via maia.cd_ref_file in the yaml

class CylinderBase(TAMREnv):
    def __init__(self, env_config):
        super().__init__(env_config)

        # set default values if necessary
        self.generate_general_defaults()

        # sliding window of per-step relative cd errors (yaml key
        # maia.reward_err_window, default 1 = instantaneous). One mpirun =
        # one episode, so a fresh list per process is also a fresh list per
        # episode. Single-bcId environments only.
        self._err_hist = []


    def get_reward(self):
        # Process all bcId entries
        rewards = []
        forces_list = []
        collect_cd = self.cfg.maia.get("collect_cd", False)
        if collect_cd:
            # collection mode: no reference needed, reward = raw cd
            cd_ref_set = None
        else:
            # training mode: yaml key maia.cd_ref_file selects the reference
            # trajectory (e.g. cd_ref_main.npy for the L10/9-10 setup)
            cd_ref_file = self.cfg.maia.get("cd_ref_file", "data/cd_ref/cd_ref.npy")
            data_set = np.load(Path(cd_ref_file))
            cd_ref_set = data_set
        for bc_id in self.bcId:
            forces = self.maiaInterface.getForce(bc_id)
            nonDim_coefficients = self.compute_nondim_coefficients(
                forces=forces,
                density=1.0, 
                referenceVelocity=self.Ma/np.sqrt(3), 
                projectionLength=self.referenceLength/self.dX
            )
            
            #reward = -np.abs(nonDim_coefficients[0]).sum() - 0 * np.abs(nonDim_coefficients[1]).sum()
            cd=nonDim_coefficients[0]
            if collect_cd:
                reward = cd
            else:
                cd_ref=cd_ref_set[self.iter]
                error = np.abs(cd - cd_ref)/cd_ref
                # tolerance reward: error beyond the target tolerance is
                # penalized steeply (relative to tol); within tolerance the
                # agent purely minimizes the absolute cell ratio. This makes
                # the optimum the plateau edge (largest w that still meets
                # tol) instead of the max-w corner the old linear form
                # -err*1 - cost*0.2 favored (cost term ~10x error leverage).
                tol = self.cfg.maia.get("reward_tol", 0.008)
                lam = self.cfg.maia.get("reward_lambda", 10.0)
                mu = self.cfg.maia.get("reward_mu", 1.0)
                # run3 fixes, all keyed off the yaml (missing keys = old
                # behavior, byte-identical):
                #   reward_err_window N: mean of the last N per-step relative
                #     errors — suppresses the adaptationInterval=100 AMR
                #     spikes and cd phase noise that eat ~80% of tol.
                #   reward_shape "softplus": smooth barrier instead of the
                #     hinge whose slope jumps 0 -> lam/tol (1250) AT the
                #     optimum; width 0.25*tol keeps the edge but removes the
                #     gradient discontinuity the policy oscillated across.
                #   reward_scale_div: global reward divisor, brings the
                #     50x per-step dynamic range back to O(1) critic targets.
                win = int(self.cfg.maia.get("reward_err_window", 1))
                if win > 1:
                    self._err_hist.append(float(error))
                    del self._err_hist[:-win]
                    err_eff = float(np.mean(self._err_hist))
                else:
                    err_eff = float(error)
                shape = self.cfg.maia.get("reward_shape", "hinge")
                if shape == "softplus":
                    width = 0.25 * tol
                    # overflow-safe softplus((err_eff - tol)/width)
                    excess = float(np.logaddexp(0.0, (err_eff - tol) / width))
                else:
                    excess = max(0.0, err_eff - tol) / tol
                # cap the penalty tail: unbounded excess once let an
                # advantage outlier blow up TanhNormal log-probs (ep17
                # gradient ~1e17). Max single-step penalty = lam * cap.
                excess = min(excess, 5.0)
                cost = self.nocells / self.nocells_init
                div = float(self.cfg.maia.get("reward_scale_div", 1.0))
                reward = (- lam * excess - mu * cost) / div
                # expose the mesh/error state for obs_augment (see
                # maia_env_core._augment_obs); scalars, already O(1)
                self._last_cost = float(np.asarray(cost).ravel()[0])
                self._last_err_rel = err_eff / tol
                # per-step reward-chain diagnostic (reads directly off the
                # values the training actually uses)
                # cd/cost/reward can be length-1 ndarrays (getForce/getNocells
                # reply as float64 vectors); scalarize for formatting only
                print(f"[rew] it {self.iter:>2} cd {float(np.asarray(cd).ravel()[0]):.4f} "
                      f"ref {float(cd_ref):.4f} "
                      f"err {100*float(error):6.3f}% errW {100*err_eff:6.3f}% "
                      f"excess {excess:6.3f} "
                      f"cells {int(np.asarray(self.nocells).ravel()[0])} "
                      f"cost {float(np.asarray(cost).ravel()[0]):.3f} "
                      f"r {float(np.asarray(reward).ravel()[0]):7.3f}", flush=True)

            #-----------------------------------
            #print("cd/cd_ref:",cd,cd_ref)
            #time.sleep(1)
            #print("forces/cd",forces,cd)
            #------------ for collect Nocell----
            #reward = self.nocells

            rewards.append(reward)
            forces_list.append(forces)
        
        # Single obj_dict with list of forces
        obj_dict = {'forces': forces_list}
        
        # Return single reward for single entry, list for multiple
        return (rewards[0] if len(self.bcId) == 1 else rewards), obj_dict
    
    def generate_general_defaults(self):
        """Set default values based on Re and nDim"""
        
        # Re number for default environment configuration, if simulated Re number 
        # differs from default values in dict AND no other environment parameters are given
        self.Re_default = 200
        
        self.default_values = {
            (200, 2): {  # Defaults for Re=200, nDim=2
                'num_substeps_per_iteration': 87,
                'xMin': 1.0,
                'xMax': 8.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },
            (20, 2): {  # Defaults for Re=20, nDim=2
                'num_substeps_per_iteration': 87,
                'xMin': 1.0,
                'xMax': 8.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },

            (40, 2): {  # Defaults for Re=40, nDim=2
                'num_substeps_per_iteration': 87,
                'xMin': 1.0,
                'xMax': 8.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },

            (1000, 2): {  # Defaults for Re=1000, nDim=2
                'num_substeps_per_iteration': 315,
                'xMin': 1.0,
                'xMax': 7.0,
                'nXProbes': 13,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },
            (3900, 2): {  # Defaults for Re=3900, nDim=2
                'num_substeps_per_iteration': 3,
                'xMin': 1.0,
                'xMax': 8.0,
                'nXProbes': 4,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 3,
                'zMin': -0.75,
                'zMax': 0.75,
                'nZProbes': 3,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 150,
            },
            (200, 3): {  # Defaults for Re=200, nDim=3
                'num_substeps_per_iteration': 650,
                'xMin': 2.0,
                'xMax': 9.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 3,
                'zMin': -1.5,
                'zMax': 1.5,
                'nZProbes': 4,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },
            (1000, 3): {  # Defaults for Re=1000, nDim=3
                'num_substeps_per_iteration': 500,
                'xMin': 2.0,
                'xMax': 9.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 3,
                'zMin': -1.5,
                'zMax': 1.5,
                'nZProbes': 4,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            },
            (3900, 3): {  # Defaults for Re=3900, nDim=3
                'num_substeps_per_iteration': 450,
                'xMin': 2.0,
                'xMax': 9.0,
                'nXProbes': 8,
                'yMin': -0.75,
                'yMax': 0.75,
                'nYProbes': 3,
                'zMin': -1.5,
                'zMax': 1.5,
                'nZProbes': 4,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 200,
            }
        }

class Cylinder(CylinderBase):
    def __init__(self, env_config):
        super().__init__(env_config)

        # Cylinder default values
        self.environment_default_values = {
            (200, 2): {  # Defaults for Re=200, nDim=2
                'num_inputs': 1,
                'MAX_CONTROL': 0.066,
                'obs_loc': np.array([0.0559616386429714, 0.04692257927213527, 0.04720008960444766, 0.04885205759590506, 0.049576385314729694, 0.04935070440473601, 0.04886895643014408, 0.048730294043475134, 0.01576000491689199, 0.03142255945206966, 0.039868105719699516, 0.042939373817770146, 0.04366214294762941, 0.043729502053658754, 0.04374798319186745, 0.04412947824279682, -0.0038183220583422684, 0.024527304117648575, 0.03667283279229167, 0.03990621602911002, 0.04059429722950755, 0.04110275281425265, 0.0415206546528763, 0.04211394256441966, 0.018416067295894074, 0.0334792029968293, 0.04089135482748351, 0.04332292804654967, 0.043659714684031216, 0.04397619999017172, 0.04420509127476318, 0.04444768305019025, 0.0570253501642947, 0.048293935615142204, 0.04836594518884364, 0.04936320076617695, 0.04944309545652571, 0.049365886517497674, 0.049321821757557414, 0.0491877105940285, 0.009591149981289657, 0.008355707068035711, 0.0033164383916478384, 0.0007097311422936538, 5.9959013695985846e-05, 0.0002567297220657931, 0.00019531179913671672, 3.241580972710866e-05, 0.007945687319803222, 0.006756155359704683, 0.0020735125202996987, 0.0001756725639333837, 2.3298602793376046e-05, 0.0003862265518204041, 0.00022763740378403772, -2.3191702605390523e-05, -0.0005342518247989851, -0.0004982842168759613, -0.00026128009798189063, -0.00047035528270488375, -9.616853161660105e-05, 0.0003065740466383104, 7.548149646749162e-05, -0.0002248796896189298, -0.008075361130189033, -0.006415722201476349, -0.0021632602329955137, -0.0008930470985338209, -0.0002098597082112803, 0.00017663802718615292, -3.9355783117083725e-05, -0.0003534998702345118, -0.009932018889020629, -0.007645816431975191, -0.0031902603071612954, -0.001136819413804758, -0.00020602418178523608, 0.00012975654018502214, -4.323182749284882e-05, -0.0003317238558612676]),
                'obs_scale': np.array([0.018416420663882417, 0.019639315097352332, 0.01604289749306669, 0.014353680018115746, 0.013658199820694227, 0.01351317870910407, 0.01344997046057137, 0.013216920305510107, 0.02344571663194875, 0.019739306649304098, 0.014221953350016513, 0.012992679904399474, 0.013210843556637382, 0.013570730820119782, 0.01358939991188357, 0.013334953294238016, 0.013568346095945387, 0.01396863058787488, 0.011096967370446463, 0.011426989496504945, 0.012564574784265198, 0.013233421330251306, 0.013415218242137223, 0.013340626105813913, 0.021762172264760984, 0.018611035505535542, 0.01357491353617258, 0.012660340809923334, 0.013133087528675763, 0.013767059814378483, 0.01408251867472272, 0.014058385488778196, 0.01902525188532788, 0.018702966095984708, 0.015492154316144077, 0.014232976593333833, 0.014004427917141144, 0.014012264533735524, 0.013883843626011494, 0.013624937947969505, 0.014828734480222355, 0.021051152532566307, 0.02389856151204324, 0.02404641661000874, 0.02320961903687994, 0.022087463522018087, 0.02123050087924538, 0.020649453035986826, 0.025420311647564083, 0.03212092136979299, 0.03158523145970719, 0.029845782572985168, 0.027987471095245922, 0.026304357578053675, 0.02505377725519111, 0.02406360972209419, 0.030134349197955584, 0.038698161862931235, 0.03541377673334607, 0.032676461815353296, 0.030356530399820548, 0.028470110496673195, 0.02699841231310917, 0.025695578046194024, 0.02612338647512072, 0.03311612577939017, 0.0324817959746371, 0.030846553762294435, 0.02900472155538386, 0.027413006060482345, 0.026129459893702876, 0.024903931029293332, 0.015069239227125617, 0.022314496695421362, 0.025307077983718063, 0.025629794433749922, 0.024870721516322608, 0.024009066660806263, 0.023313585687464212, 0.022574542718813758]),
            },
            (1000, 2): {  # Defaults for Re=1000, nDim=2
                'num_inputs': 1,
                'MAX_CONTROL': 0.05,
                'obs_loc': np.array([0.06127167573935572, 0.0533132396254755, 0.05010155363931364, 0.04849046409145222, 0.04734874681183401, 0.04664700794655979, 0.04610833922775119, 0.046105914971173466, 0.046667217217164374, 0.046891007794685705, 0.046744172327063405, 0.04644677554635488, 0.046263260757572124, 0.025870766203526938, 0.0322597623546195, 0.03637307548241092, 0.038785247394855164, 0.03998607421805303, 0.04063984582629004, 0.04112796684308469, 0.041501659003568996, 0.042058476254662996, 0.042839037692894606, 0.043515460429492975, 0.04363751577549174, 0.04356378190515878, -0.0006513078417137611, 0.017822139455678787, 0.029716806766832644, 0.03574841954450888, 0.03854340164745708, 0.040578412282705624, 0.04189670017065612, 0.04270553109254188, 0.04317665192415392, 0.043455400410855244, 0.04399738074865567, 0.04453562332101515, 0.04492223469856324, 0.02361443663105288, 0.03309805146457337, 0.03846494350981665, 0.04128891440495128, 0.042752980293134235, 0.04351593142004364, 0.04392219087302587, 0.04441639050596964, 0.04476369289072207, 0.044776155503802914, 0.04502638455143247, 0.045933204659147374, 0.046581180519049414, 0.061379019095733095, 0.05388209003421842, 0.050773052085352446, 0.050490984339741724, 0.05044500528560068, 0.05032561206520338, 0.050304147542205795, 0.049950300392708945, 0.049702253345143235, 0.04945847547171756, 0.04910985278517032, 0.04888025716208329, 0.049018019163593246, 0.010594881828154995, 0.008923438485022906, 0.005521560890591491, 0.003185727722269497, 0.0019481838242692956, 0.0012231254906266665, 0.0008064610085999635, 0.000566489261777609, 0.0007171058834455856, 0.0008506868095352904, 0.0006973928605032592, 0.0006189477868424249, 0.0005138050553222863, 0.012912151954810895, 0.009397521996340754, 0.0056973069855626585, 0.003175958447406518, 0.001994294366828843, 0.0012873205581339856, 0.0008160701589841138, 0.0002931959928093338, 0.00020336641103070745, 0.0004828615778551173, 0.0006896901790753124, 0.0007029424228484436, 0.0005416251136682356, 0.0013067873183679232, 0.0009190441498178702, 0.0009000113918775765, 0.0008148448569101039, 0.0006617462315336593, 0.0003343770643409713, 0.00010204118928371085, -5.741678893576002e-05, -0.00014916143715217305, -7.82932015827679e-05, 0.0003269003144549944, 0.0005853774909483594, 0.00041892979737720285, -0.011509348356752035, -0.008585304330554827, -0.003995077931734675, -0.0014172661113053932, -0.0006593253052544503, -0.00048590990783523746, -0.00038395558583641487, -0.0005550498125126998, -0.00033544716998301584, -0.00021317323586718414, -0.00019745120133545432, 3.114717020504821e-05, 3.123238513226826e-05, -0.011111817148425344, -0.00854315698528896, -0.004854582920614499, -0.00207374782577889, -0.0009370650980293777, -0.0006451275379672483, -0.0004488885783004956, -0.0005615729408064937, -0.000338421583467208, -0.0001557674401058009, -0.0002533193307831624, -0.0003837343106692141, -0.0002029143820942005]),
                'obs_scale': np.array([0.019694396887776366, 0.022288353403741728, 0.02184849140953891, 0.0217359753746986, 0.021135125283451336, 0.021105147121518307, 0.02077069873587657, 0.02027994668849529, 0.01981579398171656, 0.01949859701943592, 0.01937144180554508, 0.019550232227305696, 0.01967226442383472, 0.03434514655900103, 0.028087831617082042, 0.022652646802443516, 0.02187762416102494, 0.0228411035427957, 0.023006015924073055, 0.02294213839184182, 0.02280893860065048, 0.022740730251975757, 0.022079628824410006, 0.02150831536288292, 0.020995810085134313, 0.020622442241436383, 0.027999213017750355, 0.025450919186699634, 0.021684198856756185, 0.02129139704115676, 0.0215216136188346, 0.022414561877803964, 0.022945423256845544, 0.02270744578383789, 0.022164482237027883, 0.02193583252283504, 0.02153946689140667, 0.02110902808280239, 0.020681443028630633, 0.03584214774295362, 0.028248679623022917, 0.02283194509459608, 0.02113251080439478, 0.021246944817472347, 0.021386267837621743, 0.02114831435221705, 0.02084480554774439, 0.021030854306247897, 0.0212700132439852, 0.02144975824259444, 0.021389108716213665, 0.021265514240130904, 0.01949266854536123, 0.01996227993169651, 0.019644816899491668, 0.01963013068722558, 0.020059687781676848, 0.020109186224964007, 0.019962042453020884, 0.019630221916088098, 0.01934146578903266, 0.01912176673695805, 0.01925651032957669, 0.01943082259449812, 0.019406349032396228, 0.019174202690771667, 0.023644092046565302, 0.026670293949155967, 0.028075936653694913, 0.028391032144927372, 0.028274274858733586, 0.02757706887564819, 0.02696286603472341, 0.026125292318979122, 0.025333653636087115, 0.02450620903348038, 0.023566229668318388, 0.02282448968708052, 0.035966473490438015, 0.03876080082246538, 0.03831029816006832, 0.036875319179355354, 0.03472439325748535, 0.03279646645717947, 0.03092864178043919, 0.029260281355539614, 0.02775583576837237, 0.026802706981415486, 0.026086778369723927, 0.025194102496775447, 0.024523968854249165, 0.04456198232083702, 0.047658871253386956, 0.04349069401395003, 0.0401159436707659, 0.03680826801471537, 0.03460213233261041, 0.032760570134542984, 0.03114074639451296, 0.029566823007699007, 0.028061560705565244, 0.026865391884851375, 0.025887285475932026, 0.025080590625609037, 0.03674859923771982, 0.03802324232162339, 0.03697791750162248, 0.0351731525587541, 0.033258651606425785, 0.03211925461488378, 0.031486092682459305, 0.03085516590807637, 0.029846589919264373, 0.02842929032432836, 0.026917482819613682, 0.02591344848564854, 0.024898615465662466, 0.018441295463033285, 0.023339770075400383, 0.025952389247607156, 0.026743366729393318, 0.026306546573820255, 0.0257146841405611, 0.025794096789898545, 0.025867694990302656, 0.025970979514149572, 0.025934302831216963, 0.025416932702939984, 0.02458284640681201, 0.023969025639266915]),
            },
            (3900, 2): {  # Defaults for Re=3900, nDim=2
                'num_inputs': 1,
                'MAX_CONTROL': None,
                'obs_loc': None,
                'obs_scale': None,
            },
            (200, 3): {  # Defaults for Re=200, nDim=3
                'num_inputs': 2,
                'MAX_CONTROL': 0.08,
                'obs_loc': np.array([0.0]),
                'obs_scale': np.array([0.0]),
            },
            (1000, 3): {  # Defaults for Re=1000, nDim=3
                'num_inputs': 2,
                'MAX_CONTROL': 0.08,
                'obs_loc': np.array([0.0]),
                'obs_scale': np.array([0.0]),
            },
            (3900, 3): {  # Defaults for Re=200, nDim=3
                'num_inputs': 2,
                'MAX_CONTROL': 0.08,
                'obs_loc': np.array([0.0]),
                'obs_scale': np.array([1.0]),
            },
        }
        
        # merge general default values with environment default values
        self.merge_defaults(self.environment_default_values)
        
        # set default values if necessary
        self.set_defaults()
        
        # configure observation and action space
        self.configure_observations()
        self.configure_probe_dimensions()
        self.set_observation_action_spaces()
        
        self.set_default_normalization_factors()
    
    def convert_action(self, action):
        #TODO: assert length of action input in each environment - if necessary
        w = 2 + float(action[0][0]) * (1)
        # The solver's receiveDataV fills m_sensorWeight in sensorType order,
        # so with a multi-sensor toml (e.g. 3D ["INTERFACE","VORTICITY"]) a
        # bare [w] would overwrite the FIRST sensor's weight. Send the full
        # baseline vector with only the VORTICITY entry replaced; for the
        # single-sensor 2D tomls this reduces to [w] (unchanged behavior).
        try:
            stypes = self._getProperty(self.runTime_propertyFileData, "sensorType")
            sweights = self._getProperty(self.runTime_propertyFileData, "sensorWeight")
        except Exception:
            stypes = None
        if not isinstance(stypes, list) or len(stypes) <= 1:
            return [w]
        maia_action_sequence = [float(x) for x in sweights]
        maia_action_sequence[stypes.index("VORTICITY")] = w
        return maia_action_sequence
        
