import pandas as pd
import matplotlib.pyplot as plt
train=pd.read_json("data/train.jsonl", lines=True)
dev=pd.read_json("data/dev.jsonl", lines=True)
train_counts=train["risk_severity"].value_counts().sort_index()
print(train_counts)
dev_counts=dev["risk_severity"].value_counts().sort_index(ascending=True)
print(dev_counts)
axa_x=train_counts.index
axa_y=train_counts.values
grafic=plt.bar(axa_x,axa_y)
plt.title("Risk Severity Distribution - Training Set")
plt.xlabel("Risk Severity")
plt.ylabel("Number of Examples")
plt.savefig("dataset_analysis/train_distribution.png", dpi=300)
plt.show()
train_percent = (train["risk_severity"].value_counts(normalize=True).sort_index() * 100).round(2)
dev_percent= (dev["risk_severity"].value_counts(normalize=True).sort_index(ascending=True)*100).round(2)
width = 0.35
axa_x = train_percent.index
axa_y_train = train_percent.values
axa_y_dev = dev_percent.values
plt.figure()
plt.bar(axa_x - width/2, axa_y_train, width=width, label="Train")
plt.bar(axa_x + width/2, axa_y_dev, width=width, label="Dev")
plt.title("Risk Severity Distribution - Train vs Dev")
plt.xlabel("Risk Severity")
plt.ylabel("Percentage of Examples (%)")
plt.legend()
plt.savefig("dataset_analysis/train_dev_distribution.png", dpi=300)
plt.show()