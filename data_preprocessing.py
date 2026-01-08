import numpy as np
import pandas as pd
from pandas import DataFrame

# -----------------------------
# Load input CSV files
# -----------------------------
df_drug = pd.read_csv("updated_drug.csv")
extraction = pd.read_csv("extraction.csv")

mechanism = extraction["mechanism"].astype(str).to_numpy()
action    = extraction["action"].astype(str).to_numpy()
drugA     = extraction["drugA"].astype(str).to_numpy()
drugB     = extraction["drugB"].astype(str).to_numpy()

# -----------------------------
# Jaccard similarity computation
# -----------------------------
def Jaccard(matrix):
    matrix = np.asmatrix(matrix)
    numerator   = matrix * matrix.T
    denominator = (
        np.ones(np.shape(matrix)) * matrix.T
        + matrix * np.ones(np.shape(matrix.T))
        - matrix * matrix.T
    )
    return numerator / denominator

def feature_vector(feature_name, df):
    """
    Convert multi-hot encoded feature lists into a Jaccard similarity matrix.
    """
    all_feature = []
    drug_list = np.array(df[feature_name]).tolist()

    # Collect unique features
    for entry in drug_list:
        for f in entry.split("|"):
            if f not in all_feature:
                all_feature.append(f)

    # Build binary feature matrix
    feature_matrix = np.zeros((len(drug_list), len(all_feature)), dtype=float)
    df_feature = DataFrame(feature_matrix, columns=all_feature)

    for i in range(len(drug_list)):
        for f in df[feature_name].iloc[i].split("|"):
            df_feature[f].iloc[i] = 1

    # Compute Jaccard similarity for this feature space
    sim_matrix = np.array(Jaccard(np.array(df_feature)))
    print(f"{feature_name} length: {len(sim_matrix[0])}")
    return sim_matrix

# -----------------------------
# Main prepare() function
# -----------------------------
def prepare(df_drug, feature_list, mechanism, action, drugA, drugB):
    d_label = {}
    d_feature = {}

    # Join mechanism + action → event type
    d_event = [mechanism[i] + " " + action[i] for i in range(len(mechanism))]

    # Count event frequency and assign label IDs
    count = {}
    for e in d_event:
        count[e] = count.get(e, 0) + 1
    event_num = len(count)

    sorted_events = sorted(count.items(), key=lambda x: x[1], reverse=True)
    for idx, (ev, _) in enumerate(sorted_events):
        d_label[ev] = idx

    # Build stacked Jaccard similarity features
    vector = np.zeros((len(df_drug), 0), dtype=float)
    for f in feature_list:
        temp = feature_vector(f, df_drug)
        vector = np.hstack((vector, temp))

    # Map each drug to its feature vector
    for i, name in enumerate(df_drug["name"]):
        d_feature[name] = vector[i]

    # Build final (A||B) feature vectors + labels
    new_feature = []
    new_label = []

    for i in range(len(d_event)):
        fA = d_feature[drugA[i]]
        fB = d_feature[drugB[i]]
        new_feature.append(np.hstack((fA, fB)))
        new_label.append(d_label[d_event[i]])

    return np.array(new_feature), np.array(new_label), event_num

# -----------------------------
# Run preprocessing
# -----------------------------
if __name__ == "__main__":
    feature_list = ["smile", "target", "enzyme"]

    new_feature, new_label, event_num = prepare(
        df_drug, feature_list, mechanism, action, drugA, drugB
    )

    print("Dataset size:", len(new_feature))
    print("Feature matrix shape:", new_feature.shape)
    print("Label shape:", new_label.shape)
    print("Number of DDI types:", event_num)
