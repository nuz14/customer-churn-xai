
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from flask import Flask, render_template_string
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

app = Flask(__name__)

df = pd.read_csv("customer_churn.csv")
df = df.drop(columns=["customerID"], errors="ignore")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
df = df.dropna(subset=["Churn"])

X = pd.get_dummies(df.drop(columns=["Churn"])).fillna(0)
y = df["Churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=30, random_state=42,
    class_weight="balanced", n_jobs=-1
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred) * 100

explainer = LimeTabularExplainer(
    X_train.to_numpy(),
    feature_names=list(X.columns),
    class_names=["No Churn", "Churn"],
    mode="classification",
    random_state=42
)

sample = X_test.iloc[0].to_numpy(dtype=float)

def predict_fn(data):
    return model.predict_proba(pd.DataFrame(data, columns=X.columns))

prob = predict_fn(sample.reshape(1, -1))[0]

explanation = explainer.explain_instance(
    sample, predict_fn, num_features=8, num_samples=200
)

def make_graph(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()

fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["No Churn", "Churn"], ax=ax
)
graph1 = make_graph(fig)

fig, ax = plt.subplots()
ax.bar(["Accuracy", "Error"], [acc, 100-acc])
ax.set_ylim(0, 100)
graph2 = make_graph(fig)

fig, ax = plt.subplots()
df["Churn"].map({0: "No Churn", 1: "Churn"}).value_counts().plot(
    kind="bar", ax=ax
)
graph3 = make_graph(fig)

fig = explanation.as_pyplot_figure()
graph4 = make_graph(fig)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Customer Churn XAI</title>
<style>
body {font-family:Arial;background:#f3f5fa;padding:25px;color:#222}
h1 {color:#263b70;text-align:center}
.card {background:white;padding:20px;margin:18px auto;
max-width:850px;border-radius:12px;box-shadow:0 2px 10px #ddd}
img {width:100%;max-width:650px;display:block;margin:auto}
.metric {font-size:28px;color:#2874c8;font-weight:bold}
</style>
</head>
<body>
<h1>Customer Churn Prediction Dashboard</h1>
<div class="card">
<h2>Model Accuracy</h2>
<p class="metric">{{ accuracy }}%</p>
</div>
<div class="card"><h2>Customer Prediction</h2>
<p>{{ prediction }}</p>
<p>Churn Probability: {{ probability }}%</p></div>
<div class="card"><h2>Confusion Matrix</h2>
<img src="data:image/png;base64,{{ g1 }}"></div>
<div class="card"><h2>Model Accuracy Graph</h2>
<img src="data:image/png;base64,{{ g2 }}"></div>
<div class="card"><h2>Churn Distribution</h2>
<img src="data:image/png;base64,{{ g3 }}"></div>
<div class="card"><h2>LIME Explanation</h2>
<img src="data:image/png;base64,{{ g4 }}"></div>
</body></html>
"""

@app.route("/")
def home():
    return render_template_string(
        HTML, accuracy=round(acc, 2),
        prediction="Churn" if prob[1] >= 0.5 else "No Churn",
        probability=round(prob[1]*100, 2),
        g1=graph1, g2=graph2, g3=graph3, g4=graph4
    )
"""

