import os, random, re
import pandas as pd
import sys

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
                    f.write(f"{lause};{tähised1[i]}")
                else:
                    f.write(f"{lause};{tähised1[i]}\n")
            except Exception as e:
                print(e)
                print(laused1[i])

# Funktsioon salvestab vasted tüüpjuhtumite kaupa
def salvestaVasted(label2id, tüüpjuh):
    with open(f"MitmeTasemeline/{tüüpjuh}_label2id.txt", 'w') as f:
        for k, v in label2id.items():
            f.write(f"{k}:{v}\n")
    
    with open(f"MitmeTasemeline/{tüüpjuh}_id2label.txt", 'w') as f:
        for k, v in label2id.items():
            f.write(f"{v}:{k}\n")

# Funktsioon leiab tähised
def leiaTähised(vaste, liigid, indeksid):
    tähised = []
    for i in indeksid:
        praeguneLiik = liigid[i]
        label = None
        for k,v in vaste.items():
            if k in praeguneLiik.lower():
                label = v
                break
        tähised.append(label)
    print(f"{len(indeksid)} indeksit, {len(tähised)} tähist")
    return tähised

salvestaVasted({"oht": 0, "tulekahju": 1}, "üld")
oht = {"hoones": 0, "väljaspool hooneid" : 1}
salvestaVasted(oht, "oht")
tk = {"hoones": 0, "väljaspool hooneid" : 1, "metsas/maastikul": 2, "maismaasõiduki": 3}
salvestaVasted(tk, "tulekahju")


# Treening hulk
df1 = pd.read_excel("MitmeTasemeline/tulekahjud_16042026.xlsx", usecols=[3, 20, 23], names=["ID", "Sündmus", "Liik"]).drop([i for i in range(7)])
df2 = pd.read_excel("MitmeTasemeline/tulekahjuoht.xlsx", usecols=[2, 19, 30], names=["ID", "Liik", "Sündmus"]).drop([i for i in range(7)])
df = pd.concat([df1, df2], ignore_index=True)

liigid = df["Liik"].to_list()

tähised = set(["Tulekahjuoht hoones", "Tulekahjuoht väljaspool hooneid", "Tulekahju hoones", "Tulekahju väljaspool hooneid", "Maismaasõiduki tulekahju", "Tulekahju metsas/maastikul"])
tähiseLoendur = {}
for liik in liigid:
    if liik in tähiseLoendur:
        tähiseLoendur[liik] = tähiseLoendur[liik] + 1
    else:
        tähiseLoendur[liik] = 1

väljaJäetudKat = []
for k,v in tähiseLoendur.items():
    if v < 100:
        väljaJäetudKat.append(k)
        if k in tähised: tähised.remove(k)

df = df[~df["Liik"].isin(väljaJäetudKat)]
laused = df["Sündmus"].to_list()
idd = df["ID"].to_list()
liigid = df["Liik"].to_list()

idd, liigid, laused = zip(*sorted(list(zip(idd, liigid, laused)), key=lambda x: x[0]))
idd, liigid, laused = list(idd), list(liigid), list(laused)

piir = 0
while idd[piir].year < 2025:
    piir += 1

# Esimene tase -> eristame tulekahju ja ohu vahel -> labelid on 0 = oht, 1 = tulekahju
indeksid = random.sample(range(piir + 1), int(piir * 0.25))

treen_laused = [laused[i] for i in indeksid]
treen_tähised = [0 if "oht" in liigid[i].lower() else 1 for i in indeksid]

valid_laused, valid_tähised = [], []
test_laused, test_tähised = [], []

# Test ja valideerimis andmestikud
algusindeks = piir
for praeguneKuu in range(1, 13):
    loendur = 0
    while loendur + algusindeks < len(laused) and idd[algusindeks + loendur].month == praeguneKuu:
        loendur += 1
    indeksid = random.sample(range(algusindeks, algusindeks + loendur), int(loendur * 0.30))
    test_indeksid = indeksid[:len(indeksid)//2]
    valid_indeksid = indeksid[len(indeksid)//2 + 1:]

    test_laused.extend([laused[i] for i in test_indeksid])
    valid_laused.extend([laused[i] for i in valid_indeksid])

    test_tähised.extend([0 if "oht" in liigid[i].lower() else 1 for i in test_indeksid])
    valid_tähised.extend([0 if "oht" in liigid[i].lower() else 1 for i in valid_indeksid])
    algusindeks += loendur

print("Üld")
print(f"Treening: {set(treen_tähised)}")
print(f"Test: {set(test_tähised)}")
print(f"Valideerimis: {set(valid_tähised)}")

kirjuta(treen_laused, treen_tähised, "MitmeTasemeline/yld_train.csv")
kirjuta(valid_laused, valid_tähised, "MitmeTasemeline/yld_valid.csv")
kirjuta(test_laused, test_tähised, "MitmeTasemeline/yld_test.csv")

# Jaotame tk ja oht eraldi listidesse
liigid = df["Liik"].to_list()
laused = df["Sündmus"].to_list()
idd = df["ID"].to_list()

üld_liigid = [0 if "oht" in liik.lower() else 1 for liik in liigid]

oht_liigid = [liik for i, liik in enumerate(liigid) if üld_liigid[i] == 0]
oht_laused = [lause for i, lause in enumerate(laused) if üld_liigid[i] == 0]
oht_idd = [id for i, id in enumerate(idd) if üld_liigid[i] == 0]

tk_liigid = [liik for i, liik in enumerate(liigid) if üld_liigid[i] == 1]
tk_laused = [lause for i, lause in enumerate(laused) if üld_liigid[i] == 1]
tk_idd = [id for i, id in enumerate(idd) if üld_liigid[i] == 1]

# Teine tase -> eristame erineviad ohte
piir = 0
while oht_idd[piir].year < 2025:
    piir += 1

indeksid = random.sample(range(piir + 1), int(piir * 0.25))

treen_laused = [oht_laused[i] for i in indeksid]
treen_tähised = leiaTähised(oht, oht_liigid, indeksid)

valid_laused, valid_tähised = [], []
test_laused, test_tähised = [], []

# Test ja valideerimis andmestikud
algusindeks = piir
for praeguneKuu in range(1, 13):
    loendur = 0
    while loendur + algusindeks < len(oht_laused) and oht_idd[algusindeks + loendur].month == praeguneKuu:
        loendur += 1
    indeksid = random.sample(range(algusindeks, algusindeks + loendur), int(loendur * 0.30))
    test_indeksid = indeksid[:len(indeksid)//2]
    valid_indeksid = indeksid[len(indeksid)//2 + 1:]

    test_laused.extend([oht_laused[i] for i in test_indeksid])
    valid_laused.extend([oht_laused[i] for i in valid_indeksid])

    test_tähised.extend(leiaTähised(oht, oht_liigid, test_indeksid))
    valid_tähised.extend(leiaTähised(oht, oht_liigid, valid_indeksid))
    algusindeks += loendur

print("Oht")
print(f"Treening: {set(treen_tähised)}")
print(f"Test: {set(test_tähised)}")
print(f"Valideerimis: {set(valid_tähised)}")

kirjuta(treen_laused, treen_tähised, "MitmeTasemeline/oht_train.csv")
kirjuta(valid_laused, valid_tähised, "MitmeTasemeline/oht_valid.csv")
kirjuta(test_laused, test_tähised, "MitmeTasemeline/oht_test.csv")

# Teine tase -> eristame erineviad tulekahjusid
piir = 0
while tk_idd[piir].year < 2025:
    piir += 1

indeksid = random.sample(range(piir + 1), int(piir * 0.25))

treen_laused = [tk_laused[i] for i in indeksid]
treen_tähised = leiaTähised(tk, tk_liigid, indeksid)

valid_laused, valid_tähised = [], []
test_laused, test_tähised = [], []

# Test ja valideerimis andmestikud
algusindeks = piir
for praeguneKuu in range(1, 13):
    loendur = 0
    while loendur + algusindeks < len(tk_laused) and tk_idd[algusindeks + loendur].month == praeguneKuu:
        loendur += 1
    indeksid = random.sample(range(algusindeks, algusindeks + loendur), int(loendur * 0.30))
    test_indeksid = indeksid[:len(indeksid)//2]
    valid_indeksid = indeksid[len(indeksid)//2 + 1:]

    test_laused.extend([tk_laused[i] for i in test_indeksid])
    valid_laused.extend([tk_laused[i] for i in valid_indeksid])

    test_tähised.extend(leiaTähised(tk, tk_liigid, test_indeksid))
    valid_tähised.extend(leiaTähised(tk, tk_liigid, valid_indeksid))
    algusindeks += loendur

print("Tulekahjud")
print(f"Treening: {set(treen_tähised)}")
print(f"Test: {set(test_tähised)}")
print(f"Valideerimis: {set(valid_tähised)}")

kirjuta(treen_laused, treen_tähised, "MitmeTasemeline/tk_train.csv")
kirjuta(valid_laused, valid_tähised, "MitmeTasemeline/tk_valid.csv")
kirjuta(test_laused, test_tähised, "MitmeTasemeline/tk_test.csv")

