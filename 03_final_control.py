import numpy as np    #数列
import os    #保存图片
import pandas as pd     #保存csv
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt    #画图
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)    #关掉打印

#----------
#path
#----------
OUTDIR="outputs/final_control"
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
n_trials=200

#----------
#scenarios
#----------
nominal_scenario={
    "name":"caf_plus10",
    "caf_factor":1.10,
    "Tf_diff":0.0,
    "UA_factor":1.0,
    "t":t_dist
}

validation_scenarios = [
    {"name":"caf_plus30", "caf_factor":1.30, "Tf_diff":0.0, "UA_factor":1.0, "t":t_dist},
    {"name":"caf_minus20", "caf_factor":0.80, "Tf_diff":0.0, "UA_factor":1.0, "t":t_dist},
    {"name":"Tf_plus15", "caf_factor":1.0, "Tf_diff":15.0, "UA_factor":1.0, "t":t_dist},
    {"name":"Tf_minus10", "caf_factor":1.0, "Tf_diff":-10.0, "UA_factor":1.0, "t":t_dist},
    {"name":"UA_plus30", "caf_factor":1.0, "Tf_diff":0.0, "UA_factor":1.30, "t":t_dist},
    {"name":"UA_minus30", "caf_factor":1.0, "Tf_diff":0.0, "UA_factor":0.70, "t":t_dist},
    {"name":"caf_Tf_combined", "caf_factor":1.15, "Tf_diff":6.0, "UA_factor":1.0, "t":t_dist},
    {"name":"caf_UA_combined", "caf_factor":0.9, "Tf_diff":0.0, "UA_factor":0.85, "t":t_dist},
]

stress_scenario={
    "name":"caf_Tf_UA_combined",
    "caf_factor":1.2,
    "Tf_diff":5.0,
    "UA_factor":0.80,
    "t":t_dist
}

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

    Tc_move = (
        np.sum(np.abs(np.diff(Tc_pid)))/(t[-1] - t[0])
    )
    score=IAE+100*final_offset+1000*T_max_penalty+100*Tc_move

    return{
    "Kp":Kp,
    "Ki":Ki,
    "scenario":scenario["name"],
    "IAE":IAE,
    "final_offset":final_offset,
    "T_max_penalty":T_max_penalty,
    "Tc_move":Tc_move,
    "score":score,
    }

#----------
#nominal_score
#----------
def objective_nominal(trial):
    Kp = trial.suggest_float("Kp", 0.5, 80.0, log=True)
    Ki = trial.suggest_float("Ki", 1e-4, 5.0, log=True)

    result = evaluate(Kp, Ki, nominal_scenario)
    return result["score"]

# --------------------
# Optimize PI
# --------------------
study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=42)
)

study.optimize(objective_nominal, n_trials=n_trials)

best_Kp = study.best_params["Kp"]
best_Ki = study.best_params["Ki"]
best_score = study.best_value


# --------------------
# Run nominal case
# --------------------
t, _, T_open, Tc_open, _, _ = simulate(
    False, 0.0, 0.0, nominal_scenario
)

t, _, T_manual, Tc_manual, _, _ = simulate(
    True, manual_Kp, manual_Ki, nominal_scenario
)

t, _, T_optuna, Tc_optuna, _, _ = simulate(
    True, best_Kp, best_Ki, nominal_scenario
)


# --------------------
# Calculate nominal metrics
# --------------------
def get_metrics(name, Kp, Ki, t, T, Tc):
    error = T_set - T
    tail = int(0.8 * len(t))

    return {
        "controller": name,
        "Kp": Kp,
        "Ki": Ki,
        "IAE": np.trapz(np.abs(error), t),
        "final_offset": np.mean(np.abs(error[tail:])),
        "max_temperature": np.max(T),
        "Tc_move": np.sum(np.abs(np.diff(Tc))) / (t[-1] - t[0])
    }


results = []

results.append(
    get_metrics("Open-loop", 0.0, 0.0, t, T_open, Tc_open)
)

results.append(
    get_metrics(
        "Manual PI",
        manual_Kp,
        manual_Ki,
        t,
        T_manual,
        Tc_manual
    )
)

results.append(
    get_metrics(
        "Optuna PI",
        best_Kp,
        best_Ki,
        t,
        T_optuna,
        Tc_optuna
    )
)

df_comparison = pd.DataFrame(results)

df_comparison.to_csv(
    os.path.join(OUTDIR, "nominal_comparison.csv"),
    index=False
)


# --------------------
# Validation
# --------------------
validation_results = []

for scenario in validation_scenarios:
    result = evaluate(best_Kp, best_Ki, scenario)
    validation_results.append(result)

df_validation = pd.DataFrame(validation_results)

df_validation.to_csv(
    os.path.join(OUTDIR, "validation_results.csv"),
    index=False
)


# --------------------
# Console output
# --------------------
print("\nOptimized PI")
print(f"Kp = {best_Kp:.3f}")
print(f"Ki = {best_Ki:.3f}")

print("\nNominal comparison")
print(
    df_comparison[
        ["controller", "IAE", "final_offset", "max_temperature"]
    ].round(4)
)

print("\nValidation")
print(f"Mean IAE = {df_validation['IAE'].mean():.3f} K min")
print(f"Worst IAE = {df_validation['IAE'].max():.3f} K min")


# --------------------
# Figure 1: reactor temperature
# --------------------
plt.figure(figsize=(9, 5))

plt.plot(t, T_open, label="Open-loop")
plt.plot(t, T_manual, label="Manual PI")
plt.plot(t, T_optuna, label="Optuna PI")
plt.axhline(
    T_set,
    color="black",
    linestyle=":",
    label="Tset"
)

plt.xlabel("Time / min")
plt.ylabel("Reactor temperature / K")
plt.title("Controller comparison")
plt.grid()
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTDIR, "temperature_comparison.png"),
    dpi=300
)


# --------------------
# Figure 2: coolant temperature
# --------------------
plt.figure(figsize=(9, 5))

plt.plot(t, Tc_open, label="Open-loop")
plt.plot(t, Tc_manual, label="Manual PI")
plt.plot(t, Tc_optuna, label="Optuna PI")

plt.xlabel("Time / min")
plt.ylabel("Coolant temperature / K")
plt.title("Controller actions")
plt.grid()
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTDIR, "coolant_comparison.png"),
    dpi=300
)


# --------------------
# Figure 3: validation
# --------------------
df_validation = df_validation.sort_values("IAE")

plt.figure(figsize=(10, 5))

plt.bar(
    df_validation["scenario"],
    df_validation["IAE"],
    color="tab:green"
)

plt.xlabel("Validation scenario")
plt.ylabel("IAE / K min")
plt.title("PI performance under validation disturbances")
plt.xticks(rotation=30)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTDIR, "validation_iae.png"),
    dpi=300
)

# --------------------
# Figure 4: stress test
# --------------------
t_stress, _, T_stress, Tc_stress, _, _ = simulate(
    True,
    best_Kp,
    best_Ki,
    stress_scenario
)

fig, (ax0, ax1) = plt.subplots(
    2,
    1,
    figsize=(9, 7),
    sharex=True
)

# Reactor temperature
ax0.plot(
    t_stress,
    T_stress,
    color="red",
    label="Reactor temperature"
)

ax0.axhline(
    T_set,
    color="black",
    label="Tset"
)

ax0.set_ylabel("Reactor temperature / K")
ax0.set_title("Stress test: reactor temperature and coolant limitation")
ax0.grid()
ax0.legend()

# Coolant temperature
ax1.plot(
    t_stress,
    Tc_stress,
    color="blue",
    label="Coolant temperature"
)

ax1.axhline(
    Tc_min,
    color="black",
    label="Tc minimum"
)

ax1.set_xlabel("Time / min")
ax1.set_ylabel("Coolant temperature / K")
ax1.grid()
ax1.legend()

fig.tight_layout()

fig.savefig(
    os.path.join(OUTDIR, "stress_test_combined.png"),
    dpi=300
)
plt.show()