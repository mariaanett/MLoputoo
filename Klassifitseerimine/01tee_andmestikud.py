import random, re
import pandas as pd

# Järgnev funktsioon kirjutab failid label2id ja id2label ehk tüüpjuhtumile vastav id ning id vastav tüüpjuhtum
def salvestaVasted(label2id, id2label):
    with open("label2id.txt", 'w') as f:
        for k, v in label2id.items():
            f.write(f"{k}:{v}\n")
    
    with open("id2label.txt", 'w') as f:
        for k, v in id2label.items():
            f.write(f"{k}:{v}\n")

# Järgnev funktsioon kirjutab failid, kus on sündmuse tekst ja tüüpjuhtumile vastav tähis
def kirjuta(laused, tähised, fail):
    indeksid = list(range(len(laused)))
    random.shuffle(indeksid)
    laused1 = [laused[i] for i in indeksid]
    tähised1 = [tähised[i] for i in indeksid]

    with open(fail, "w", encoding="utf-8") as f:
        f.write(f"text;labels\n")
        for i in range(len(laused1)):
            try:
                lause = laused1[i].replace("\n", " ")
                lause = re.sub(r"\d{2}:\d{2} ", "", lause) 
                lause = re.sub(r"> \d{3} > ", "", lause)
                if i == len(laused) - 1:
                    f.write(f"{lause};{tähised1[i]}") # faili lõppu tühja rida ei tee
                else:
                    f.write(f"{lause};{tähised1[i]}\n")
            except Exception as e:
                print(e)
                print(laused1[i])

valid_laused, valid_tähised = [], []
test_laused, test_tähised = [], []

# Treening hulk
df = pd.read_excel("Klassifitseerimine/kõik_sündmused.xlsx", usecols=[1, 8, 9], names=["ID", "Liik", "Sündmus"]).drop([i for i in range(7)])
df = df[df["Liik"] != "!Sisestamata!"]
liigid = df["Liik"].to_list()

tähised = set()
tähiseLoendur = {}
for liik in liigid:
    tähised.add(liik)
    if liik in tähiseLoendur:
        tähiseLoendur[liik] = tähiseLoendur[liik] + 1
    else:
        tähiseLoendur[liik] = 1

väljajäetudKat = []
for k,v in tähiseLoendur.items():
    if v < 100:
        if k == 'Õnnetus veekogul':
            pass
        väljajäetudKat.append(k)
        if k in tähised: tähised.remove(k)
    
label2id, id2label = {}, {}
for idx, tähis in enumerate(sorted(list(tähised))):
    label2id[tähis] = idx
    id2label[idx] = tähis

salvestaVasted(label2id, id2label)

df = df[~df["Liik"].isin(väljajäetudKat)]
laused = df["Sündmus"].to_list()
idd = df["ID"].to_list()
liigid = df["Liik"].to_list()

# Leiame indeksi, kust algavad 2025 aasta kirjed (2022-2025 aastad on treenimis hulgas)
piir = 0
while int(str(idd[piir])[:2]) < 25:
    piir += 1

indeksid = random.sample(range(piir + 1), int(piir * 0.25)) 

treen_laused = [laused[i] for i in indeksid]
treen_tähised = [label2id[liigid[i]] for i in indeksid]


# Test ja valideerimis hulk
algusIndeks = piir
for praeguneKuu in range(1, 13):
    loendur = 0
    while loendur + algusIndeks < len(laused) and int(str(idd[algusIndeks + loendur])[2:4]) == praeguneKuu:
        loendur += 1
    indeksid = random.sample(range(algusIndeks, algusIndeks + loendur), int(loendur * 0.30))
    test_idxs = indeksid[:len(indeksid)//2]
    valid_idxs = indeksid[len(indeksid)//2 + 1:]

    test_laused.extend([laused[i] for i in test_idxs])
    valid_laused.extend([laused[i] for i in valid_idxs])

    test_tähised.extend([label2id[liigid[i]] for i in test_idxs])
    valid_tähised.extend([label2id[liigid[i]] for i in valid_idxs])
    algusIndeks += loendur

print(f"Treening: {set(treen_tähised)}")
print(f"Test: {set(test_tähised)}")
print(f"Valideerimine: {set(valid_tähised)}")

kirjuta(treen_laused, treen_tähised, "train.csv")
kirjuta(valid_laused, valid_tähised, "valid.csv")
kirjuta(test_laused, test_tähised, "test.csv")
