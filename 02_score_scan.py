import numpy as np
import os
import pandas as pd
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

#----------
#path
#----------
OUTDIR="outputs/score_scan"
os.makedirs(OUTDIR,exist_ok=True)

#----------
#parameters
#----------
tau_ss=19.97
ca_ss=0.068    #kmol/m^3
T_ss=337.39
T_set=T_ss
safe=20    #K
T_max_safe=T_set+safe

caf_base=2.0    #kmol/m^3
Tf_base=298

Tc_base=298
Tc_min=Tc_base-safe
Tc_max=Tc_base+safe

Tm = 298

cp = 4    #kJ/(kg*K)
km = 0.004    #min^-1
E = 1.5 * 10**4    #K
rho = 10**3    #kg/m^3
deltaHR = -2.2 * 10**5    #kJ/kmol
UA_VR = 340    #kj/(m^3*min*K)

eps=1e-6

t_dist=20    #min

#manual PID
I0=0.0
manual_Kp=1.0
manual_Ki=0.01

#optuna
n_trials=300

#----------
#scenarios
#----------
calibration_scenarios = [
    {"name": "caf_plus20", "caf_factor": 1.20, "Tf_diff": 0.0, "UA_factor": 1.0, "t": t_dist},
    {"name": "caf_minus10", "caf_factor": 0.90, "Tf_diff": 0.0, "UA_factor": 1.0, "t": t_dist},
    {"name": "Tf_plus10", "caf_factor": 1.0, "Tf_diff": 10.0, "UA_factor": 1.0, "t": t_dist},
    {"name": "Tf_minus5", "caf_factor": 1.0, "Tf_diff": -5.0, "UA_factor": 1.0, "t": t_dist},
    {"name": "UA_plus20", "caf_factor": 1.0, "Tf_diff": 0.0, "UA_factor": 1.20, "t": t_dist},
    {"name": "UA_minus20", "caf_factor": 1.0, "Tf_diff": 0.0, "UA_factor": 0.80, "t": t_dist},
]
#----------
#calculations
#----------
cpv = rho * cp

def k_fun(T):
    return km * np.exp(-E * (1 / T - 1 / Tm))

y0_init=[ca_ss,T_set,I0]

def simulate(pid_on,Kp,Ki,scenario):
    def ode(t,y):   
        if t<scenario["t"]:
            caf_now=caf_base
            Tf_now=Tf_base
            UA_now=UA_VR
        else:
            caf_now=caf_base*scenario["caf_factor"]
            Tf_now=Tf_base+scenario["Tf_diff"]
            UA_now=UA_VR*scenario["UA_factor"]

        ca,T,I=y
        k=k_fun(T)

        if pid_on:
            error=T_set-T
            dIdt=error
            mv=Kp*error+Ki*I
            Tc_now=Tc_base+mv
            Tc_now=np.clip(Tc_now,Tc_min,Tc_max)

        else:
            dIdt=0
            Tc_now=Tc_base
            
        dcadt=(caf_now-ca)/tau_ss-k*ca
        dTdt=UA_now/cpv*(Tc_now-T)+(Tf_now-T)/tau_ss-deltaHR/cpv*k*ca
        return [dcadt,dTdt,dIdt]

    t = np.linspace(0, 500, 5001)

    sol = solve_ivp(
        ode,
        t_span=(0, 500),
        y0=y0_init,
        t_eval=t,
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
        max_step=0.1,
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    ca, T, I = sol.y    
    caf_t = np.where(
        t < scenario["t"],
        caf_base,
        caf_base * scenario["caf_factor"]
    )        
    error=T_set-T
    if pid_on:    
        mv=Kp*error+Ki*I
        Tc_t=Tc_base+mv
        Tc_t=np.clip(Tc_t,Tc_min,Tc_max)

    else:    
        Tc_t = np.full_like(t, Tc_base)

    xa=1-ca/caf_t
    
    return t,ca,T,Tc_t,error,xa

def evaluate(Kp,Ki,scenario):
    t, ca_pid, T_pid, Tc_pid, e_pid, xa_pid = simulate(True,Kp,Ki,scenario)

    IAE=np.trapz(np.abs(e_pid),t)

    tail=int(0.8*len(t))
    final_offset=np.mean(np.abs(e_pid[tail:]))
  
    T_max_penalty = max(0.0, np.max(T_pid) - T_max_safe)

    Tc_move = np.sum(np.abs(np.diff(Tc_pid))) / (t[-1] - t[0])

    return{
    "Kp":Kp,
    "Ki":Ki,
    "scenario":scenario["name"],
    "IAE":IAE,
    "final_offset":final_offset,
    "T_max_penalty":T_max_penalty,
    "Tc_move":Tc_move,
    }

#----------
#scan
#----------
scan_records = []
rng = np.random.default_rng(42)
for i in range(100):
    Kp = 10 ** rng.uniform(np.log10(0.5), np.log10(80.0))
    Ki = 10 ** rng.uniform(np.log10(1e-4), np.log10(5.0))
    for scenario in calibration_scenarios:
        result = evaluate(Kp, Ki, scenario)
        scan_records.append(result)

df_scan = pd.DataFrame(scan_records)
components = ["IAE", "final_offset", "T_max_penalty", "Tc_move"]
df_summary = df_scan[components].agg(["min", "mean", "max"]).T
df_summary.to_csv(
    os.path.join(OUTDIR, "score_scan.csv")
)

print("\n=== Score component ranges ===")
print(df_summary)