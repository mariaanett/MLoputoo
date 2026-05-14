from sklearn.metrics import confusion_matrix, precision_score, recall_score
import json, os

def loe_fail(fail):
    with open(fail, encoding="utf-8") as json_fail:
        return json.load(json_fail)

def paki_lahti(olem):
    return olem["märgendid"], [s.lower() for s in olem["sõnad"]], olem["algusindeks"], olem["lõpuindeks"]

# Järgnev funktsioon kontrollib kas kaks indeksi paari kattuvad
def kattuvad(s1, e1, s2, e2):
    if s1 < e2 <= e1:
        return True
    if s2 < e1 <= e2:
        return True
    return False

meid_huvitavad = {"LOC", "PER", "ORG"}
for kaust in os.listdir("Andmed/tulemus"):
    if kaust == "märgendatud":
        continue
    print(f"Arvutan {kaust} põhjal")

    # ÕIGE -> õigesti tuvastatud (tp), PAKKUMINE -> mitu korda ennustati(tp+fn), PÄRISELT -> palju päriselt eksisteerib (tp+fp)
    tulemus = {"LOC_ÕIGE": 0, "LOC_PAKKUMINE": 0, "LOC_PÄRISELT": 0, 
           "ORG_ÕIGE": 0, "ORG_PAKKUMINE": 0, "ORG_PÄRISELT": 0, 
           "PER_ÕIGE": 0, "PER_PAKKUMINE": 0, "PER_PÄRISELT": 0,
           "SÕNA_ÕIGE": 0, "SÕNA_PAKKUMINE": 0, "SÕNA_PÄRISELT": 0,
           "TÄPSELT_ÕIGE":0}
    for fail in os.listdir(f"Andmed/tulemus/{kaust}"):
        päris = loe_fail(f"Andmed/tulemus/märgendatud/{fail}") # päris andmed
        ner = loe_fail(f"Andmed/tulemus/{kaust}/{fail}") # NER poolt tuvastatud andmed
    
        for i in range(len(päris)):
            märgendidT, sõnadT, algusT, lõppT = paki_lahti(päris[i]["olemid"])
            märgendidN, sõnadN, algusN, lõppN = paki_lahti(ner[i]["olemid"])
            
            for märgend in meid_huvitavad:
                tulemus[f"{märgend}_PÄRISELT"] += sum([1 if õige_märgend == märgend else 0 for õige_märgend in märgendidT])
                tulemus[f"{märgend}_PAKKUMINE"] += sum([1 if pakutud_märgend == märgend else 0 for pakutud_märgend in märgendidN])

            tulemus["SÕNA_PAKKUMINE"] += len([i for i in märgendidN if i in meid_huvitavad])
            tulemus["SÕNA_PÄRISELT"] += len([i for i in märgendidT if i in meid_huvitavad])
            for i1 in range(len(märgendidT)):
                for j1 in range(len(märgendidN)):
                    if algusT[i1] == algusN[j1] and lõppT[i1] == lõppN[j1]:
                        tulemus["WORD_CORRECT"] += 1
                    if algusT[i1] == algusN[j1] and lõppT[i1] == lõppN[j1] and märgendidT[i1] == märgendidN[j1]:
                        tulemus["EXACT_CORRECT"] += 1

            päris_indeks, ner_indeks = 0, 0
            jätaVahele = ["CNR", "NR", "EM", "IK"]

            per = set()
            perT = set()
            for i1 in range(len(märgendidT)):
                for j1 in range(len(märgendidN)):
                    if kattuvad(algusT[i1], lõppT[i1], algusN[j1], lõppN[j1]):
                        if märgendidT[i1] == märgendidN[j1]:
                            tulemus[f"{märgendidT[i1]}_CORRECT"] += 1
                    if märgendidT[i1] == "PER":
                        perT.add((märgendidT[i1], sõnadT[i1], algusT[i1], lõppT[i1]))
                    if märgendidN[j1] == "PER":
                        per.add((märgendidN[j1], sõnadN[j1], algusN[j1], lõppN[j1]))


    for prefiks in ["LOC", "PER", "ORG", "SÕNA"]:
        c, g, p = tulemus[prefiks + "_ÕIGE"],  tulemus[prefiks + "_PAKKUMINE"], tulemus[prefiks + "_PÄRISELT"]
        täpsus = c/g
        saagis = c/p

        print(f"{prefiks} täpsus {round(täpsus * 100, 3)}% ehk {g} ennustusest {c} on õiged")
        print(f"{prefiks} saagis {round(saagis * 100, 3)}% ehk {p} päris asjast {c} on õiged")

    c, g, p = tulemus["TÄPSELT_ÕIGE"],  tulemus["SÕNA_PAKKUMINE"], tulemus["SÕNA_PÄRISELT"]
    täpsus = c/g
    saagis = c/p

    print(f"Täielike matchide täpsus {round(täpsus * 100, 3)}% ehk {g} ennustusest {c} on õiged")
    print(f"Täielike matchide saagis {round(saagis * 100, 3)}% ehk {p} päris asjast {c} on õiged")
    print()

hist = {"LOC": {}, "PER": {}, "ORG": {}}
for fail in os.listdir(f"Andmed/tulemus/alg"):
    ner = loe_fail(f"Andmed/tulemus/alg/{fail}")

    for i in range(len(ner)):
        märgendidN, sõnadN, algusN, lõppN = paki_lahti(ner[i]["entities"])
        
        for idx in range(len(märgendidN)):
            märgend = märgendidN[idx]
            sõna = sõnadN[idx].lower()
            if märgend in hist:
                if sõna in hist[märgend]:
                    hist[märgend][sõna] = hist[märgend][sõna] + 1
                else:
                    hist[märgend][sõna] = 1

print(sum([v for _, v in hist["LOC"].items()]) , sorted([(k, v) for k,v in hist["LOC"].items() if v > 3], key=lambda x: x[1], reverse=True))
print(sum([v for _, v in hist["PER"].items()]) , sorted([(k, v) for k,v in hist["PER"].items() if v > 3], key=lambda x: x[1], reverse=True))
print(sum([v for _, v in hist["ORG"].items()]) , sorted([(k, v) for k,v in hist["ORG"].items() if v > 3], key=lambda x: x[1], reverse=True))