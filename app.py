from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load final model bundle
bundle = joblib.load("C:\\Users\\PC 20\\Desktop\\fraud_detection_system\\models\\final_fraud_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
threshold = bundle["threshold"]
features = bundle["features"]

# Load clustering model and clustered data
cluster_bundle = joblib.load(
    "C:\\Users\\PC 20\\Desktop\\fraud_detection_system\\models\\provider_cluster_model.pkl"
)
kmeans = cluster_bundle["kmeans"]
cluster_risk_map = cluster_bundle["cluster_risk_map"]

# Load clustered provider dataset for visualization
clustered_df = pd.read_csv(
    "C:\\Users\\PC 20\\Desktop\\fraud_detection_system\\data\\processed\\provider_clustered.csv"
)

# Load PCA model
pca = joblib.load(
    "C:\\Users\\PC 20\\Desktop\\fraud_detection_system\\models\\pca_model.pkl"
)

# Load provider PCA data
provider_pca_df = pd.read_csv(
    "C:\\Users\\PC 20\\Desktop\\fraud_detection_system\\data\\processed\\provider_pca.csv"
)


# Count providers per cluster risk
cluster_counts = (
    clustered_df["cluster_risk"]
    .value_counts()
    .to_dict()
)


@app.route("/", methods=["GET", "POST"])
def index():
    risk = None
    probability = None
    explanation = None
    risk_level = None

    avg_claim = ""
    claim_count = ""
    beneficiary_count = ""
    active_days = ""

    if request.method == "POST":
        avg_claim = float(request.form.get("avg_claim", 0))
        claim_count = int(request.form.get("claim_count", 0))
        beneficiary_count = int(request.form.get("beneficiary_count", 0))
        active_days = int(request.form.get("active_days", 0))
        if avg_claim <= 0 or claim_count <= 0:
            risk = "INVALID INPUT"
            probability = "-"
            explanation = "Please enter valid provider activity details."
            risk_level = "medium"
            return render_template(
                "index.html",
                risk=risk,
                probability=probability,
                explanation=explanation,
                risk_level=risk_level
            )


        # Internally estimate missing features
        std_claim = np.log1p(avg_claim * 0.3)
        total_claim_amount = np.log1p(avg_claim * claim_count)
        fraud_similarity = min(1.0, claim_count / 50)

        input_vector = [
            avg_claim,               
            std_claim,               
            total_claim_amount,      
            claim_count,             
            beneficiary_count,       
            active_days,             
            fraud_similarity         
        ]

        data = pd.DataFrame([input_vector], columns=features)
        data_scaled = scaler.transform(data)
        
        user_pca = pca.transform(data_scaled)
        user_x = float(user_pca[0][0])
        user_y = float(user_pca[0][1])

        plt.figure(figsize=(7, 5))

        colors = {
            "LOW": "green",
            "MEDIUM": "orange",
            "HIGH": "red"
        }

        # Plot historical providers
        for risk, color in colors.items():
            subset = provider_pca_df[provider_pca_df["cluster_risk"] == risk]
            plt.scatter(
                subset["pca_x"],
                subset["pca_y"],
                c=color,
                alpha=0.3,
                s=10,
                label=f"{risk} Risk"
            )

        # Plot user input
        plt.scatter(
            user_x,
            user_y,
            c="black",
            s=120,
            marker="X",
            label="Your Input"
        )

        plt.legend()
        plt.title("Provider Risk Clusters and Relative Behavioral Position")
        plt.xlabel("Overall Provider Behavior Intensity")
        plt.ylabel("Behavioral Variability")

        plt.tight_layout()

        plot_path = "C:\\Users\\PC 20\Desktop\\fraud_detection_system\\app\\static\\cluster_with_user.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()



        # Assign user input to nearest cluster
        cluster_id = kmeans.predict(data_scaled)[0]
        cluster_risk = cluster_risk_map[cluster_id]

        # Distance to cluster center (interpretability)
        cluster_distance = round(
            np.linalg.norm(
                kmeans.cluster_centers_[cluster_id] - data_scaled[0]
            ),
            3
        )

        prob = model.predict_proba(data_scaled)[0][1]

        # Risk interpretation based on clustering
        risk = cluster_risk
        risk_level = cluster_risk.lower()

        explanation = (
            f"Provider behavior is closest to the {cluster_risk} risk cluster "
            f"(distance = {cluster_distance})."
        )



        probability = round(prob * 100, 2)

        print("---- NEW REQUEST ----")
        print("avg_claim:", avg_claim)
        print("claim_count:", claim_count)
        print("beneficiary_count:", beneficiary_count)
        print("active_days:", active_days)
        print("ENGINEERED FEATURES:")
        print("std_claim:", std_claim)
        print("total_claim_amount:", total_claim_amount)
        print("fraud_similarity:", fraud_similarity)
        print("RAW FRAUD PROBABILITY:", prob)
        print("THRESHOLD:", threshold)



    return render_template(
        "index.html",
        risk=risk,
        probability=probability,
        explanation=explanation,
        risk_level=risk_level,
        cluster_distance=cluster_distance if request.method == "POST" else None,
        cluster_counts=cluster_counts,
        plot_ready=True,
        avg_claim=avg_claim,
        claim_count=claim_count,
        beneficiary_count=beneficiary_count,
        active_days=active_days,

    )



if __name__ == "__main__":
    app.run(debug=True)
