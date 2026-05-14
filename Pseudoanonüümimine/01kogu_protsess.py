# Importimine
import pandas as pd, os, re
from transformers import BertForTokenClassification, BertConfig, pipeline, BertTokenizerFast

os.environ['REQUESTS_CA_BUNDLE'] = 'C:/Users/60110140842/pip/smit_ca.pem'

# Komandod ja juhid on list ennikuid kujul (lühike, pikk) -> [(RAK, Rakvere), ...]
komandod = pd.read_csv("Andmed/algsed/komandod.csv", delimiter=";")["lühinimi"].tolist() # Komandode lühendid
komandodPikk = pd.read_csv("Andmed/algsed/komandod.csv", delimiter=";")["nimi"].tolist() # Komandode nimed
koosKomando = [(komandod[i], komandodPikk[i]) for i in range(len(komandod))]

välijuhid = pd.read_csv("Andmed/algsed/välijuhtide_grupid.csv", delimiter=";")["lühinimi"].tolist() # Välijuhtide lühendid
välijuhidPikk = pd.read_csv("Andmed/algsed/välijuhtide_grupid.csv", delimiter=";")["nimi"].tolist() # Välijuhtide nimed
koosVälijuht = [(välijuhid[i], välijuhidPikk[i]) for i in range(len(välijuhid))]

# Loend mida mudel ei arvesta (Sageli esinevad sõnad, mis mudel tuvastab valesti ja rikub meie tulemust)
# stoppList on list sõnedest, mis tuleks vahele jätta      -> [teataja, ...]
stoppList = [r"\bteataja(l|le|ga)?\b", r"\bhk op ?juht\b", r"\bop ?juht\b", r"\bhk.op.juht\b", r"\bmööduja\b", r"\bhk\b", r"\bop\b", r"\bjuht\b", r"\bP ?\d{1,2}\b",
            r"\blog\b", r"\bjrcc(:|-|-le|-ga)?\b", r"\bdroon\b", r"\bjet(t|i)\b", r"\bjääl\b", r"\baste\b", r"^\d{1,2}$", r"^p$", r"\batv\b", r"\bats\b", r"\bhäk\b", r"\blüli\b",
            r"pääste", r"opsms", r"\btel\b", r"\bjuga\b", r"\balarm\b", r"häire", r"\butv(-ga)?\b"
            r"\[ISIKUKOOD\]", r"\[TELNR\**\]", r"\[EMAIL\**\]", r"\[AUTO\**\]"]# Regexi asendused tuleb ka vahele jätta

# Järgnev funktsioon töötleb kogu sündmuse
def töötle(sündmus, NLP):
    sündmus = puhasta(sündmus)
    sündmus = anonümiseeri(sündmus)
    märgendid, sõnad, algused, lõpud = leiaNerTulemus(sündmus, NLP)
    märgendid, sõnad, algused, lõpud = koonda(märgendid, sõnad, algused, lõpud, sündmus)
    õiged, vahelejäetud = eemaldaEbavajalikud(märgendid, sõnad, algused, lõpud, koosKomando, koosVälijuht, stoppList)
    return õiged, vahelejäetud, sündmus

# Järgnev funktsioon puhastab sündmuse laused
def puhasta(sündmus):
    laused = re.split(r"\n", sündmus)

    puhtad = []
    for rida in laused:
        rida = re.sub(r"\"", "", rida)
        rida = re.sub(r"'", "", rida)
        rida = re.sub(r"\d{2}:\d{2} ", "", rida) # enamus ridade alguses kell
        rida = re.sub(r"> \d{3} > ", "", rida) # logi märkimis muster

        laused = re.split(r"[.?!]\s*", rida)
        if len(laused) > 1: # Rida koosneb mitmest lausest, eraldame need
            rida = ". ".join([l.strip() for l in laused])
        if len(rida) < 3:
            continue
        puhtad.append(rida.strip())
    return ". ".join(puhtad)

# Järgnev funktsioon lisab telefoni nr maski lausesse
def maskiTelNr(grupp):
    pikkus = len(grupp.group()) - 7
    return "[TELNR" + "*"* pikkus + "]"

# Järgnev funktisioon lisab emaili maski lausesse
def maskiMeil(grupp):
    pikkus = len(grupp.group()) - 7
    return "[EMAIL" + "*"* pikkus + "]"

# Järgnev funktsioon lisab auto nr maski lausesse
def maskiAutoNr(grupp):
    pikkus = len(grupp.group()) - 6
    return "[AUTO" + "*"* pikkus + "]"

# Järgnev funktsioon anonümiseerib isikukoodi, telefoni nr, emaili ja auto nr lausetes
def anonümiseeri(sündmus):
    ### ISIKUKOOD ###
    # regex [[1-6]\d{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])\d{4}]
    sündmus  = re.sub(r"[1-6]\d{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])\d{4}", "[ISIKUKOOD]", sündmus)
    
    ### TELEFONI NR ###
    # regex [([0+]\d{1,3})? ?\d{7,8}]
    muster = re.compile(r"([0+]\d{1,3} )?\d{7,8}")
    while True:
        sündmus, loendur = muster.subn(maskiTelNr, sündmus)
        if loendur == 0:
            break

    ### EMAIL ###
    muster = re.compile(r"[a-zA-Z]+@[a-zA-Z]+\.[a-zA-Z]+")
    while True:
        sündmus, loendur = muster.subn(maskiMeil, sündmus)
        if loendur == 0:
            break
   
    ### AUTO NR ###
    # regex [\d{3}\s?[A-Za-z]{3}]
    muster = re.compile(r"\d{3}\s?[A-Za-z]{3}")
    while True:
        sündmus, loendur = muster.subn(maskiAutoNr, sündmus)
        if loendur == 0:
            break

    return sündmus

# Järgnev funktsioon loob sündmustest ner ennustuse tulemuse
def leiaNerTulemus(sündmus, NLP):
    laused = sündmus.split(". ")
    nihe = 0
    märgendid, sõnad, algused, lõpud = [], [], [], []
    for i in range(len(laused)):
        ner = NLP(laused[i])
        
        for olem in ner:
            märgendid.append(olem["olem"])
            sõnad.append(olem["sõna"])
            algused.append(olem["algus"] + nihe)
            lõpud.append(olem["lõpp"] + nihe)

        nihe += len(laused[i]) + 2

    return märgendid, sõnad, algused, lõpud

# Järgnev funktsioon eemaldab NER mudeli poolt lisatud B ja I liited ning koondab omavahel olemid, mis peaks koos olema
def koonda(märgendid, sõnad, algused, lõpud, sündmus):
    if len(märgendid) == 1:
        märgendid[0] = märgendid[0].replace("B-", "").replace("I-", "")
        return märgendid, sõnad, algused, lõpud
    i = 0
    while i < len(märgendid) - 1:
        eemalda = False
        märgendid[i] = märgendid[i].replace("B-", "").replace("I-", "")
        märgendid[i + 1] = märgendid[i + 1].replace("B-", "").replace("I-", "")
        if märgendid[i] == märgendid[i + 1] and lõpud[i] == algused[i + 1]: # samad märgendid ja indeksid järjest
            sõnad[i] = sõnad[i] + sõnad[i + 1].replace("#", "")
            lõpud[i] = lõpud[i + 1]
            eemalda = True
        elif märgendid[i] == märgendid[i + 1] and lõpud[i] + 1 == algused[i + 1]: # samad märgendid ja indeksid 1se vahega, nt eesnimi perenimi
            sõnad[i] = sõnad[i] + " " + sõnad[i + 1].replace("#", "")
            lõpud[i] = lõpud[i + 1]
            eemalda = True       
        elif lõpud[i] + 1 == algused[i + 1]: # erinevad märgendid, aga indeksite järgi koos tühikuga
            print("Erinevad märgendid tühikuga koos", märgendid[i], märgendid[i + 1], sõnad[i], sõnad[i + 1])
            sõnad[i] = sõnad[i] + " " + sõnad[i + 1].replace("#", "")
            lõpud[i] = lõpud[i + 1]
            eemalda = True  
        elif lõpud[i] == algused[i + 1]: # erinevad märgendid, aga indeksite järgi koos
            print("Erinevad märgendid koos", märgendid[i], märgendid[i + 1], sõnad[i], sõnad[i + 1])
            sõnad[i] = sõnad[i] + sõnad[i + 1].replace("#", "")
            lõpud[i] = lõpud[i + 1]
            eemalda = True 
        if eemalda:
            märgendid.pop(i + 1)
            sõnad.pop(i + 1)
            algused.pop(i + 1)
            lõpud.pop(i + 1)
            i -= 1
        i += 1
    return paranda(märgendid, sõnad, algused, lõpud, sündmus)

# Järgnev funktsioon abiks, kui sõna koosneb rohkem kui ühest tokenist, aga klassifitseeritakse ainult üks token
def paranda(märgendid, sõnad, algused, lõpud, sündmus):
    stopp = " .!,?"
    eemalda = []
    for i in range(len(märgendid)):
        praegune = algused[i]
        while praegune > 0 and sündmus[praegune] not in stopp: # juhul kui start indeksi ees on asju, võtame need olemi sisse
            praegune -= 1
        algused[i] = praegune + (0 if praegune == 0 else 1)
        
        praegune = lõpud[i]
        while praegune < len(sündmus) and sündmus[praegune] not in stopp: # juhul kui end indeksi taga on asju, võtame need olemi sisse
            praegune += 1
            if i < len(märgendid) - 1 and praegune == algused[i + 1]: # Kontrollime, kas sõidame järgmise märgendiga kokku
                praegune = lõpud[i + 1]
                eemalda.append(i + 1)
        lõpud[i] = praegune
        sõnad[i] = sündmus[algused[i] : lõpud[i]]
    
    if eemalda:
        märgendid = [märgend for i, märgend in enumerate(märgendid) if i not in eemalda]
        sõnad = [sõna for i, sõna in enumerate(sõnad) if i not in eemalda]
        algused = [algus for i, algus in enumerate(algused) if i not in eemalda]
        lõpud = [lõpp for i, lõpp in enumerate(lõpud) if i not in eemalda]
    return märgendid, sõnad, algused, lõpud

# Järgnev funktsioon eemaldab ebavajalikud lause osad
def eemaldaEbavajalikud(märgendid, sõnad, algused, lõpud, komandod, juhid, stoppList):
    meidHuvitavad = {"LOC", "PER", "ORG"}
    märgendidN, sõnadN, algusedN, lõpudN = [], [], [], [] # NER
    märgendidS, sõnadS, algusedS, lõpudS, põhjused = [], [], [], [], [] # Vahelejäetud
    for i in range(len(märgendid)):
        jätaVahele = False
        põhjus = []
        if märgendid[i] not in meidHuvitavad:
            jätaVahele = True
            põhjus.append("TAG on " + märgendid[i])
        
        if not jätaVahele:
            # Kontrollime kas tuvastasime mingi komando
            for l, p in komandod:
                if re.search(r"\bTAG ?P? ?\d{0,}\b".replace("TAG", l), sõnad[i], re.I | re.M):
                    jätaVahele = True
                    põhjus.append("MATCHIB l komandoga " + l)
                if re.search(r"\bTAG ?P? ?\d{0,}\b".replace("TAG", p), sõnad[i], re.I | re.M):
                    jätaVahele = True
                    põhjus.append("MATCHIB p komandoga " + p)
                if jätaVahele:
                    break
            # Või juhi
            for l, p in juhid:
                if re.search(r"\bTAG ?P? ?\d{0,}\b".replace("TAG", l), sõnad[i], re.I | re.M):
                    jätaVahele = True
                    põhjus.append("MATCHIB l juhiga " + l)
                if re.search(r"\bTAG ?P? ?\d{0,}\b".replace("TAG", p), sõnad[i], re.I | re.M):
                    jätaVahele = True
                    põhjus.append("MATCHIB p juhiga " + p)
                if jätaVahele:
                    break
            # Või midagi stopp listist
            for p in stoppList:
                if re.search(p, sõnad[i], re.I | re.M):
                    jätaVahele = True
                    põhjus.append("ÜHTIB stopplistist " + p)
                if jätaVahele:
                    break

        if jätaVahele:
            märgendidS.append(märgendid[i])
            sõnadS.append(sõnad[i])
            algusedS.append(algused[i])
            lõpudS.append(lõpud[i])
            põhjused.append(";".join(põhjus))
        else:
            märgendidN.append(märgendid[i])
            sõnadN.append(sõnad[i])
            algusedN.append(algused[i])
            lõpudN.append(lõpud[i])

    return (märgendidN, sõnadN, algusedN, lõpudN), (märgendidS, sõnadS, algusedS, lõpudS, põhjused)


# EstBERT NER v2 rakendamine
fast = BertTokenizerFast.from_pretrained("C:/Users/60110140842/Desktop/EstBERT_NER_v2")
config = BertConfig.from_pretrained("C:/Users/60110140842/Desktop/EstBERT_NER_v2/config.json", local_files_only=True)
bertner = BertForTokenClassification.from_pretrained("C:/Users/60110140842/Desktop/EstBERT_NER_v2", config=config, use_safetensors=True, local_files_only=True)
nlp = pipeline("ner", model=bertner, tokenizer=fast)

# Mall iga sündmuse jaoks, mis sisaldab sündmuse id, sündmuse kirjeldust, sündmuses leiduvaid olemeid ja sõnu mis jäeti vahele lausetes
mall = """{
    "id":"ID",
    "sündmus":"SÜNDMUS",
    "olemid":OLEM,
    "vahelejäetud":VAHELEJÄETUD
    }"""

# Olemite mall, mis sisaldab sündmuses leiduvaid tage, tagidega seotud sõnu ja sõnade algus ning lõpu indekseid
olemiMall = """{
        "märgendid":MÄRGENDILIST,
        "sõnad":SÕNALIST,
        "algusindeks":ALGUSLIST,
        "lõpuindeks":LÕPULIST
    }"""

# Vahele jäetud sõnade mall, mis sisaldab sõnade tage, sõnu, sõna algus- ja lõpuindeksit ja vahele jätmise põhjust
vahelejäetudMall = """{
        "märgendid":MÄRGENDILIST,
        "sõnad":SÕNALIST,
        "algusindeks":ALGUSLIST,
        "lõpuindeks":LÕPULIST,
        "põhjus":PÕHJUSELIST
    }"""

tee_märgendatud = False
if tee_märgendatud:
    kõikMärgendid = ["[PER]","[GPE]","[LOC]","[ORG]","[PROD]","[EVENT]","[DATE]","[TIME]","[TITLE]","[MONEY]","[PERCENT]","[NR]","[EM]","[CNR]"]

    for fail in os.listdir("Andmed/märgendatud"):
        df = pd.read_excel("Andmed/märgendatud/" + fail, usecols=[1,20], names=["ID", "Sündmus"]).drop([i for i in range(6)])

        ids = df["ID"].tolist()
        sündmused = df["Sündmus"].tolist() 

        tulemus = "["
        for i, sündmus in enumerate(sündmused):
            sündmus = puhasta(sündmus)

            märgendid, sõnad, algused, lõpud = [], [], [], []
            jooksev = ""
            sees = False
            nihe = 0

            for j, täht in enumerate(sündmus):
                if täht == '[':
                    sees = True
                if sees:
                    jooksev += täht
                if täht == ']':
                    sees = False
                    if str(jooksev) in kõikMärgendid:
                        sõne = sündmus[j + 1:].split("[" + '/' + jooksev[1:])[0]
                        märgendid.append(jooksev.replace("[", "").replace("]", ""))
                        sõnad.append(sõne)
                        algused.append(j + 1 - len(jooksev) - nihe)
                        lõpud.append(j + 1 + len(sõne) - len(jooksev) - nihe)
                        nihe += 2 * len(jooksev) + 1
                    jooksev = ""

            for tag in kõikMärgendid:
                sündmus = re.sub(r"\[tag\]".replace("märgend", tag[1:-1]), "", sündmus)
                sündmus = re.sub(r"\[/tag\]".replace("märgend", tag[1:-1]), "", sündmus)

            olem = olemiMall.replace("MÄRGENDILIST", str(märgendid).replace("'", "\"")).replace("SÕNALIST", str(sõnad).replace("'", "\"")).replace("ALGUSLIST", str(algused)).replace("LÕPULIST", str(lõpud))
            vaheleJäetud = olemiMall.replace("MÄRGENDILIST", "[]").replace("SÕNALIST", "[]").replace("ALGUSLIST", "[]").replace("LÕPULIST", "[]")

            täidetud = mall.replace("ID_PLACEHOLDER", str(ids[i])).replace("SÜNDMUSE_PLACEHOLDER", sündmus).replace("ENTITY", entity).replace("SKIPPED", skipped)
            tulemus += täidetud + ","

        tulemus = tulemus[:-1] + "]"
        with open(f"Andmed/tulemus/märgendatud/{fail.replace(".xlsx", "")}_tulemus.json", "w", encoding="utf-8") as f:
            f.write(tulemus)

# Järgnev funktsioon asendab märgendid vastavate pseudoanonümiseerimis maskidega
def leiaAsendus(märgend):
    if märgend == "PER":
        return "[NIMI]"
    if märgend == "ORG":
        return "[ORG]"
    if märgend == "LOC":
        return "[AADRESS]"
    return None

tee_algsed = True
if tee_algsed:
    for fail in os.listdir("Andmed/algsed"):
        if fail.endswith(".csv"):
            continue
        df = pd.read_excel("Andmed/algsed/" + fail, usecols=[1,19], names=["ID", "Sündmus"]).drop([i for i in range(6)])

        ids = df["ID"].tolist()
        sündmused = df["Sündmus"].tolist()
        tulemus = []

        for i, sündmus in enumerate(sündmused):
            õiged, vaheleJäetud, sündmus = töötle(sündmus, nlp)
            märgendidT, sõnadT, algusedT, lõpudT = õiged
            märgendidS, sõnadS, algusedS, lõpudS, reasons = vaheleJäetud

            olem = olemiMall.replace("MÄRGENDILIST", str(märgendidT).replace("'", "\"")).replace("SÕNALIST", str(sõnadT).replace("'", "\"")).replace("ALGUSLIST", str(algusedT)).replace("LÕPULIST", str(lõpudT))
            vahelej = olemiMall.replace("MÄRGENDILIST", str(märgendidS).replace("'", "\"")).replace("SÕNALIST", str(sõnadS).replace("'", "\"")).replace("ALGUSLIST", str(algusedS)).replace("LÕPULIST", str(lõpudS))

            täidetud = mall.replace("ID", str(ids[i])).replace("SÜNDMUS", sündmus).replace("OLEM", olem).replace("VAHELEJÄETUD", vahelej)
            tulemus.append(täidetud)

        with open(f"Andmed/tulemus/alg/{fail.replace("_MÄRGENDAMATA.xlsx", "")}_tulemus.json", "w", encoding="utf-8") as f:
            f.write(f"[{','.join(tulemus)}]")

pseudoanonüümi = False
if pseudoanonüümi:
    for fail in os.listdir("Andmed/algsed"):
        if fail.endswith(".csv"):
            continue
        df = pd.read_excel("Andmed/algsed/" + fail, usecols=[1,19], names=["ID", "Sündmus"]).drop([i for i in range(6)])

        ids = df["ID"].tolist()
        sündmused = df["Sündmus"].tolist()
        tulemus = []

        for i, sündmus in enumerate(sündmused):
            õiged, vaheleJäetud, _ = töötle(sündmus, nlp)
            märgendT, sõnaT, algusedT, lõpudT = õiged
            märgendidS, sõnadS, algusedS, lõpudS, reasons = vaheleJäetud

            sündmus = anonümiseeri(sündmus)
            sündmus = re.sub(r"\**", "", sündmus, flags = re.I | re.M)
           
            for j in range(len(märgendT)):
                sündmus = re.sub(re.escape(sõnaT[j]), leiaAsendus(märgendT[j]), sündmus, flags = re.I | re.M)
            tulemus.append(sündmus)

        pd.DataFrame({
            "ID": ids,
            "Algne": sündmused,
            "Anonümiseeritrud": tulemus
        }).to_excel("Andmed/anonümiseeritud/" + fail, index=False)