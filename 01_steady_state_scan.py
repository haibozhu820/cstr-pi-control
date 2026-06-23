import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

#----------
#path
#----------
OUTDIR="outputs/steady_state_scan"
os.makedirs(OUTDIR,exist_ok=True)

#----------
#filters
#----------
Tmin=250    #K
Tmax=500    #K
tau_min=1
tau_max=100

xass_min=0.95
Tss_max=340    #K
Re_safe=-0.02
Im_safe=1e-3

#----------
#parameters
#----------
Tf = 298    #K
Tm = 298    #K
Ta = 298    #K

cp = 4    #kJ/(kg*K)
caf = 2    #kmol/m^3
km = 0.004    #min^-1
E = 1.5 * 10**4    #K
rho = 10**3    #kg/m^3
deltaHR = -2.2 * 10**5    #kJ/kmol
UA_VR = 340    #kj/(m^3*min*K)

eps=1e-4

#----------
#calculations
#----------
cpv = rho * cp

def k_fun(T):
    return km * np.exp(-E * (1 / T - 1 / Tm))

def dk_dT(T):
    k = k_fun(T)
    return k*E/T**2

def ca_fun(T,tau):
    k = k_fun(T)
    return caf / (1 + k * tau)

def xa_fun(ca):
    return 1-ca / caf

def function(T,tau):
    k = k_fun(T)
    ca = ca_fun(T,tau)
    return UA_VR / cpv * (Ta - T) + (Tf - T) / tau - deltaHR / cpv * k * ca

def jacobian(ca,T,tau):
    k = k_fun(T)
    dkdT=dk_dT(T)

    j11=-1/tau-k
    j12=-ca*dkdT
    j21=-deltaHR/cpv*k
    j22=-UA_VR/cpv-1/tau-deltaHR/cpv*ca*dkdT
    
    J=np.array([
        [j11,j12],
        [j21,j22]
    ])

    return J

#----------
#initialize lists
#----------
tau_array = np.logspace(-3, 3, 5000)
T_array=np.linspace(Tmin,Tmax,2000)

tau_list=[]
Tss_list=[]
cass_list=[]
xass_list=[]
max_Re_list=[]
max_Im_list=[]
state_list=[]

#----------
#steady state check
#----------
for tau_i in tau_array:
    for j in range(len(T_array)-1):
        T_left=T_array[j]
        T_right=T_array[j+1]
        f_left=function(T_left,tau_i)
        f_right=function(T_right,tau_i)
        if f_left*f_right<0:
            T_ss=brentq(function,T_left,T_right,args=(tau_i,))
            ca_ss=ca_fun(T_ss,tau_i)
            xa_ss=xa_fun(ca_ss)
            tau_list.append(tau_i)
            Tss_list.append(T_ss)
            cass_list.append(ca_ss)
            xass_list.append(xa_ss)
            J=jacobian(ca_ss,T_ss,tau_i)
            eigvals=np.linalg.eigvals(J)
            max_Re=np.max(np.real(eigvals))
            max_Im=np.max(np.abs(np.imag(eigvals)))
            max_Re_list.append(max_Re)
            max_Im_list.append(max_Im)
            if max_Re<0:
                state="stable"
            else:
                state="unstable"

            state_list.append(state)

#----------
#tables
#----------
df_global=pd.DataFrame({
"tau":tau_list,
"Tss":Tss_list,
"cass":cass_list,
"xass":xass_list,
"max_Re":max_Re_list,
"imag":max_Im_list,
"state":state_list
})

df_candidates = df_global[
    (df_global["tau"] >= tau_min) &
    (df_global["tau"] <= tau_max) &
    (df_global["state"] == "stable") &
    (df_global["xass"] >= xass_min) &
    (df_global["Tss"] <= Tss_max) &
    (df_global["max_Re"] < Re_safe) &
    (df_global["imag"] < Im_safe)
].copy()

df_candidates.to_csv(os.path.join(OUTDIR,"v1_candidates.csv"), index=False)

#----------
#find oscillation points approximately
#----------
df_branch = df_global.sort_values(["tau", "Tss"]).copy()
df_branch["branch"] = df_branch.groupby("tau").cumcount()

oscillation_points = []

for branch_id, sub in df_branch.groupby("branch"):
    sub = sub.sort_values("tau").reset_index(drop=True)

    for i in range(len(sub) - 1):
        row1 = sub.iloc[i]
        row2 = sub.iloc[i + 1]

        re_changes_sign = row1["max_Re"] * row2["max_Re"] < 0
        complex_eigenvalue = row1["imag"] > 1e-5 or row2["imag"] > 1e-5

        if re_changes_sign and complex_eigenvalue:
            if abs(row1["max_Re"]) < abs(row2["max_Re"]):
                critical_row = row1
            else:
                critical_row = row2

            oscillation_points.append({
                "branch": branch_id,
                "tau": critical_row["tau"],
                "Tss": critical_row["Tss"],
                "xass": critical_row["xass"],
                "abs_Re": abs(critical_row["max_Re"])
            })

df_oscillation = pd.DataFrame(
    oscillation_points,
    columns=["branch", "tau", "Tss", "xass", "abs_Re"]
)

#----------
#find turning points approximately
#----------
root_count = (
    df_global.groupby("tau")
    .size()
    .reset_index(name="number_of_roots")
)

turning_points = []

for i in range(len(root_count) - 1):
    tau1 = root_count.iloc[i]["tau"]
    tau2 = root_count.iloc[i + 1]["tau"]

    count1 = root_count.iloc[i]["number_of_roots"]
    count2 = root_count.iloc[i + 1]["number_of_roots"]

    if count1 != count2:
        # Turning point is between tau1 and tau2.
        # Because tau is logarithmic, use geometric mean.
        tau_near = np.sqrt(tau1 * tau2)

        # Use the side with more roots to estimate the temperature.
        if count1 > count2:
            tau_with_more_roots = tau1
        else:
            tau_with_more_roots = tau2

        points_near = df_global[
            df_global["tau"] == tau_with_more_roots
        ]

        temperatures = np.sort(points_near["Tss"].values)

        if len(temperatures) >= 2:
            differences = np.diff(temperatures)
            j = np.argmin(differences)

            T_near = 0.5 * (
                temperatures[j] +
                temperatures[j + 1]
            )
        else:
            continue

        ca_near = ca_fun(T_near, tau_near)

        turning_points.append({
            "tau": tau_near,
            "Tss": T_near,
            "xass": xa_fun(ca_near)
        })

df_turning = pd.DataFrame(
    turning_points,
    columns=["tau", "Tss", "xass"]
)

print("\nTurning points:")
print(df_turning)

print("\nCritical oscillation points:")
print(df_oscillation)

#----------
#results
#----------
df_plot = df_global.copy()

#----------
#Figure 1: Tss(tau)
#----------
plt.figure(figsize=(8, 5))

for state, sub in df_plot.groupby("state"):
    if state in ["stable", "unstable"]:
        plt.scatter(
            sub["tau"],
            sub["Tss"],
            s=8,
            label=state
        )

if not df_turning.empty:
    plt.scatter(
        df_turning["tau"],
        df_turning["Tss"],
        color="red",
        marker="X",
        s=120,
        label="turning point",
        zorder=10
    )

if not df_oscillation.empty:
    plt.scatter(
        df_oscillation["tau"],
        df_oscillation["Tss"],
        color="blue",
        marker="D",
        s=90,
        label="critical oscillation",
        zorder=10
    )

plt.xlabel("tau / min")
plt.ylabel("Tss / K")
plt.title("Steady-state scan: Tss(tau)")
plt.grid(True)
plt.legend()
plt.xscale("log")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTDIR, "T(tau)_steady_state_scan.png"),
    dpi=300,
    bbox_inches="tight"
)

#----------
#Figure 2: xA(tau)
#----------
plt.figure(figsize=(8, 5))

for state, sub in df_plot.groupby("state"):
    if state in ["stable", "unstable"]:
        plt.scatter(
            sub["tau"],
            sub["xass"],
            s=8,
            label=state
        )

if not df_turning.empty:
    plt.scatter(
        df_turning["tau"],
        df_turning["xass"],
        color="red",
        marker="X",
        s=120,
        label="turning point",
        zorder=10
    )

if not df_oscillation.empty:
    plt.scatter(
        df_oscillation["tau"],
        df_oscillation["xass"],
        color="blue",
        marker="D",
        s=90,
        label="critical oscillation",
        zorder=10
    )

plt.xlabel("tau / min")
plt.ylabel("xA")
plt.title("Steady-state scan: xA(tau)")
plt.grid(True)
plt.legend()
plt.xscale("log")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTDIR, "xA(tau)_steady_state_scan.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()
