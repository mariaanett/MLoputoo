from transformers import pipeline, RobertaTokenizer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
import matplotlib.pyplot as plt

# Funktsioon tähiste lugemiseks
def loeTähised(label2idFail):
    with open(label2idFail, "r") as f:
        lines = f.readlines()
    return [l.split(":")[0] for l in lines]

# Funktsioon loeb salvestatud vasted
def loeVasted(id2labelFail):
    with open(id2labelFail, "r") as f:
        lines = f.readlines()

    vaste = {}
    for l in lines:
        osad = l.split(":")
        vaste[int(osad[0])] = osad[1].strip()
    return vaste

tähised = loeTähised("label2id.txt")
id2label = loeVasted("id2label.txt")

tokeniseerija = RobertaTokenizer.from_pretrained("./Klassifitseerimine/est-roberta", local_files_only=True)
üld = pipeline(
    "text-classification",
    model="./MitmeTasemeline/mudelid/est-roberta-yld",
    tokenizer=tokeniseerija
)
oht = pipeline(
    "text-classification",
    model="./MitmeTasemeline/mudelid/est-roberta-oht",
    tokenizer=tokeniseerija
)
tk = pipeline(
    "text-classification",
    model="./MitmeTasemeline/mudelid/est-roberta-tk",
    tokenizer=tokeniseerija
)

with open("./MitmeTasemeline/test.csv", "r", encoding="UTF-8") as f:
    f.readline()
    read = f.readlines()

def leiaVanaVaste(üld, alumine):
    vaste = { 0 : { 0: 4, 1: 5 },
                1 : { 0: 1, 1: 3, 2: 2, 3: 0 }}
    return vaste[üld][alumine]

õiged = 0
kokku = 0
y_true, y_pred = [], []
for rida in read:
    rida = rida.strip()
    try:
        ennustus1 = int(üld(rida[:-2], truncation=True, max_length=512)[0]["label"].split("_")[1])
        if ennustus1 == 0:
            ennustus2 = int(oht(rida[:-2], truncation=True, max_length=512)[0]["label"].split("_")[1])
        else:
            ennustus2 = int(tk(rida[:-2], truncation=True, max_length=512)[0]["label"].split("_")[1])

        ennustus = leiaVanaVaste(ennustus1, ennustus2)
        päris = int(rida.split(";")[-1])
        if ennustus == päris:
            õiged += 1
        else:
            print(f"ootasin {päris}, aga sain {ennustus}")
        kokku += 1
        y_true.append(päris)
        y_pred.append(ennustus)
    except Exception as e:
        print("viga", e)
        pass


print(f"{õiged} õiget {kokku}-st ehk {(õiged/kokku)*100}%")


y_true = [id2label[id] for id in y_true]
y_pred = [id2label[id] for id in y_pred]

cm = confusion_matrix(y_true, y_pred, labels=tähised)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=tähised)
disp.plot()
plt.xticks(rotation=90)
plt.show()

täpsus = precision_score(y_true, y_pred, average="weighted")
saagis = recall_score(y_true, y_pred, average="weighted")
print("Üldine täpsus ", täpsus)
print("Üldine saagis ", saagis)

täpsus = precision_score(y_true, y_pred, average=None)
saagis = recall_score(y_true, y_pred, average=None)
print("Klassipõhine täpsus ", täpsus)
print("Klassipõhine saagis ", saagis)