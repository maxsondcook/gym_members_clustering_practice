"""Gym member clustering analysis.

Step 1: hold out 30% of members as a test set. Scaling and k-means are fit
only on the remaining 70%. The test set is used later to evaluate fit.

Step 2: cluster training members on who they are and how they use the gym.
member_id is an identifier. monthly_extras_spend is the commercial outcome
used later for the credit decision, not a usage feature, so both are left out.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "Data" / "gym_members.csv"
OUTPUT_DIR = Path(__file__).parent / "output"
RANDOM_STATE = 42
TEST_SIZE = 0.30
K_RANGE = range(1, 9)

# Who they are, and how they use the gym. Not the id, and not extras spend.
FEATURE_COLUMNS = [
    "age",
    "visits_per_month",
    "avg_visit_minutes",
    "classes_per_month",
    "months_member",
]


def load_members(path: Path = DATA_PATH) -> pd.DataFrame:
    members = pd.read_csv(path)
    if len(members) != 330:
        raise ValueError(f"Expected 330 members, found {len(members)}")
    return members


def split_members(
    members: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly set aside test_size of members. Returns (train, test)."""
    train, test = train_test_split(
        members,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def scale_training(train: pd.DataFrame) -> tuple[StandardScaler, pd.DataFrame]:
    """Fit the scaler on the training members only."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train[FEATURE_COLUMNS])
    scaled_frame = pd.DataFrame(scaled, columns=FEATURE_COLUMNS, index=train.index)
    return scaler, scaled_frame


def fit_k_range(scaled_train: pd.DataFrame) -> dict[int, KMeans]:
    """Fit k-means for k = 1..8. Inertia is the within-group sum of squares."""
    models = {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        model.fit(scaled_train)
        models[k] = model
    return models


# Elbow of the training curve. Drops stay large through k=4, then flatten.
CHOSEN_K = 4

# Names follow the centroid order produced by KMeans(random_state=42).
SEGMENT_NAMES = {
    0: "Newcomers",
    1: "Long-timers",
    2: "Floor regulars",
    3: "Class regulars",
}


def plot_training_elbow(models: dict[int, KMeans], path: Path) -> None:
    ks = list(models)
    spreads = [models[k].inertia_ for k in ks]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, spreads, marker="o", color="#1f4e79")
    ax.axvline(CHOSEN_K, color="#c45911", linestyle="--", linewidth=1, label=f"elbow at k={CHOSEN_K}")
    ax.legend()
    ax.set_xlabel("Number of groups (k)")
    ax.set_ylabel("Within-group spread (sum of squared distances)")
    ax.set_title("Training set: within-group spread vs k")
    ax.set_xticks(ks)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def test_spread(model: KMeans, scaled_test: pd.DataFrame) -> float:
    """Sum of squared distances from each test member to the nearest training center.

    Uses the centers already fitted on the training set. Does not refit.
    """
    return float(-model.score(scaled_test))


def plot_train_and_test(
    train_spreads: dict[int, float],
    test_spreads: dict[int, float],
    path: Path,
) -> None:
    ks = list(train_spreads)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(ks, [train_spreads[k] for k in ks], marker="o", color="#1f4e79", label="Training")
    ax.plot(ks, [test_spreads[k] for k in ks], marker="o", color="#c45911", label="Test")
    ax.axvline(CHOSEN_K, color="#5b5b5b", linestyle="--", linewidth=1, label=f"k={CHOSEN_K}")
    ax.set_xlabel("Number of groups (k)")
    ax.set_ylabel("Within-group spread (sum of squared distances)")
    ax.set_title("Within-group spread vs k: training and test")
    ax.set_xticks(ks)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Credit nets +$5 when extras spend is under $20, and -$10 when it is $20 or more.
# A segment gets the credit only when that sum is positive for its training members.
EXTRAS_THRESHOLD = 20.0
CREDIT_NET_LOW_SPEND = 5.0
CREDIT_NET_HIGH_SPEND = -10.0


def credit_net(extras_spend: float) -> float:
    if extras_spend < EXTRAS_THRESHOLD:
        return CREDIT_NET_LOW_SPEND
    return CREDIT_NET_HIGH_SPEND


def segment_credit_policy(train: pd.DataFrame, labels) -> dict[int, bool]:
    """Give a segment the credit when the training members in it net the gym money."""
    spend = train["monthly_extras_spend"].to_numpy()
    policy = {}
    for segment in range(CHOSEN_K):
        in_segment = labels == segment
        nets = [credit_net(value) for value in spend[in_segment]]
        policy[segment] = sum(nets) > 0
    return policy


def assign_segment(
    member: dict,
    scaler: StandardScaler,
    model: KMeans,
    credit_policy: dict[int, bool],
) -> dict:
    """Return the segment name and whether that segment gets the $10 credit.

    member keys are the clustering features. Extras spend is not used to assign
    the segment; the credit follows the segment decision.
    """
    row = pd.DataFrame([{column: member[column] for column in FEATURE_COLUMNS}])
    scaled = pd.DataFrame(scaler.transform(row[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    segment = int(model.predict(scaled)[0])
    return {
        "segment_id": segment,
        "segment": SEGMENT_NAMES[segment],
        "gets_credit": credit_policy[segment],
    }


def centroids_in_original_units(
    model: KMeans, scaler: StandardScaler
) -> pd.DataFrame:
    centers = scaler.inverse_transform(model.cluster_centers_)
    return pd.DataFrame(centers, columns=FEATURE_COLUMNS)


def main() -> None:
    members = load_members()
    train, test = split_members(members)

    print(f"All members: {len(members)}")
    print(f"Training set (70%): {len(train)}")
    print(f"Test set (30%): {len(test)}")
    print(f"random_state={RANDOM_STATE}")
    overlap = set(train["member_id"]) & set(test["member_id"])
    print(f"Shared member_ids: {len(overlap)}")

    scaler, scaled_train = scale_training(train)
    models = fit_k_range(scaled_train)
    elbow_path = OUTPUT_DIR / "training_elbow.png"
    plot_training_elbow(models, elbow_path)

    print("\nFeatures:", ", ".join(FEATURE_COLUMNS))
    print("Left out: member_id, monthly_extras_spend")
    print("\nTraining within-group spread:")
    previous = None
    for k, model in models.items():
        drop = "" if previous is None else f"  drop {previous - model.inertia_:.1f}"
        print(f"  k={k}: {model.inertia_:.1f}{drop}")
        previous = model.inertia_

    chosen = models[CHOSEN_K]
    labels = chosen.labels_
    centers = centroids_in_original_units(chosen, scaler)
    centers.insert(0, "members", pd.Series(labels).value_counts().sort_index())
    centers.insert(0, "segment", [SEGMENT_NAMES[i] for i in centers.index])
    pd.set_option("display.float_format", lambda v: f"{v:.1f}")
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 140)
    print(f"\nChosen k={CHOSEN_K} centroids (original units):")
    print(centers.to_string(index=False))
    print(f"\nElbow plot: {elbow_path}")

    scaled_test = pd.DataFrame(
        scaler.transform(test[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
    )
    train_spreads = {k: float(model.inertia_) for k, model in models.items()}
    test_spreads = {k: test_spread(model, scaled_test) for k, model in models.items()}
    comparison_path = OUTPUT_DIR / "elbow_train_test.png"
    plot_train_and_test(train_spreads, test_spreads, comparison_path)

    print("\nTest within-group spread (nearest training center, no refit):")
    previous = None
    for k in K_RANGE:
        spread = test_spreads[k]
        drop = "" if previous is None else f"  drop {previous - spread:.1f}"
        print(f"  k={k}: {spread:.1f}{drop}")
        previous = spread

    baseline = test_spreads[1]
    chosen_spread = test_spreads[CHOSEN_K]
    print(
        f"\nTest baseline (k=1): {baseline:.1f}"
        f"\nTest v1 (k={CHOSEN_K}): {chosen_spread:.1f}"
        f"\nReduction: {baseline - chosen_spread:.1f}"
        f" ({100 * (baseline - chosen_spread) / baseline:.0f}%)"
    )
    print(f"Comparison plot: {comparison_path}")

    policy = segment_credit_policy(train, labels)
    print("\nTraining extras spend and credit decision:")
    for segment in range(CHOSEN_K):
        in_segment = labels == segment
        extras = train.loc[in_segment, "monthly_extras_spend"]
        low = int((extras < EXTRAS_THRESHOLD).sum())
        nets = extras.map(credit_net).sum()
        print(
            f"  {SEGMENT_NAMES[segment]}: n={in_segment.sum()}, "
            f"mean extras ${extras.mean():.1f}, "
            f"under $20: {low}/{in_segment.sum()}, "
            f"net if all get credit ${nets:.0f}, "
            f"credit={'yes' if policy[segment] else 'no'}"
        )

    all_scaled = pd.DataFrame(
        scaler.transform(members[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
    )
    all_segments = chosen.predict(all_scaled)
    member_nets = members["monthly_extras_spend"].map(credit_net)
    baseline_net = float(member_nets.sum())
    gets_credit = pd.Series(all_segments).map(policy).to_numpy()
    v1_net = float(member_nets[gets_credit].sum())
    print("\nMonthly net from the $10 credit, all 330 members:")
    print(f"  Baseline (credit to everyone): ${baseline_net:.0f}")
    print(f"  v1 (credit to Newcomers only): ${v1_net:.0f}")
    print(f"  Difference (v1 minus baseline): ${v1_net - baseline_net:.0f}")
    for segment in range(CHOSEN_K):
        in_segment = all_segments == segment
        print(
            f"  {SEGMENT_NAMES[segment]}: n={int(in_segment.sum())}, "
            f"net if credited ${member_nets[in_segment].sum():.0f}"
        )

    new_member = {
        "age": 30,
        "visits_per_month": 4,
        "avg_visit_minutes": 42,
        "classes_per_month": 1,
        "months_member": 5,
        "monthly_extras_spend": 10,
    }
    decision = assign_segment(new_member, scaler, chosen, policy)
    print(
        f"\nNew member -> {decision['segment']}, "
        f"credit={'yes' if decision['gets_credit'] else 'no'}"
    )


if __name__ == "__main__":
    main()
