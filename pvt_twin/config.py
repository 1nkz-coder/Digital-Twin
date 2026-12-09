"""Central configuration. Every number used by the pipeline lives here so that the
thesis (Chapter 3) and the code can be checked against one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "PVT_Griffin_dataset_updated_v1.xlsx"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

YEAR = 2019
STEP_MIN = 15                     # modelling resolution (March–December)
MODEL_MONTHS = range(3, 13)       # January–February are hourly: EDA only
SPLIT = (0.70, 0.15, 0.15)        # per-month, date-ordered
DAY_G = 50.0                      # W/m2, daytime threshold for Model A and scoring
PUMP_G = 150.0                    # W/m2, pump-on proxy (Abdul-Ganiyu et al., 2020)

# Module data (Table 3.2) and fitted single-diode parameters (Table 3.6)
MODULES = {
    "pv": dict(name="Solimpeks SOL60S-270W", Pn=270.0, cells=60, area=1.640 * 0.992,
               alpha_sc=0.05 / 100 * 9.31,
               I_L_ref=9.3308, I_o_ref=1.5336e-10, R_s=0.2612, R_sh_ref=116.6, a_ref=1.5446,
               temp_col="T4"),
    "pvt": dict(name="Solimpeks Volther PowerVolt", Pn=200.0, cells=72, area=1.326,
                alpha_sc=0.06 / 100 * 5.67,
                I_L_ref=5.7051, I_o_ref=8.4633e-11, R_s=0.7745, R_sh_ref=2.77e10, a_ref=1.8620,
                temp_col="T2"),
}
DT_CELL_BACK = 3.0                # K at 1000 W/m2 (King et al., 2004)
M_DOT = 0.0456                    # kg/s, estimated effective flow (Section 3.4.2)
CP = 4186.0                       # J/(kg K)
UA_PVT = 25.0 * 1.326             # W/K, lumped loss conductance used by thermal faults (design assumption)

# Measurement/model noise added to observed electrical values (Section 3.6.1)
NOISE = dict(I=0.02, P=0.02, V=0.005)

# Fault classes (Table 3.9)
CLASSES = ["F0_normal", "F1_soiling", "F2_shading", "F3_bypass_short", "F4_series_R",
           "F5_open_circuit", "F6_pump_failure", "F7_reduced_flow", "F8_contact_loss", "F9_sensor"]

WINDOW = 16                       # 4 h sequence window for Models B and C
SEEDS_FAULT = list(range(10))     # Monte Carlo replicates of the test streams
SEEDS_TRAIN = list(range(5))      # training seeds
TRAIN_COPIES = 5                  # independently injected copies of the training set (augmentation)

TARGETS = dict(A_macro_f1=0.85, A_min_recall=0.80, B_r2=0.85, C_auc=0.80, C_fpr=0.15)
