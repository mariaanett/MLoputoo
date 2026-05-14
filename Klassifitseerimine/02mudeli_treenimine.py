from transformers import TrainingArguments, AutoModelForSequenceClassification, Trainer, RobertaTokenizer, DataCollatorWithPadding
from datasets import load_dataset
import numpy as np
import os

mudeliNr = len(os.listdir("./Klassifitseerimine/mudelid"))
print("Treenin mudelit " + str(mudeliNr))

andmestik = load_dataset("csv", data_files={
    "train": "train.csv",
    "validation": "valid.csv"},
    delimiter=";",
    encoding="utf-8",
    on_bad_lines="skip"
)

# Funktsioon leiab tüüpjuhtumite arvu 
def leiaTüüpjuhtumiteArv(vastavuseFail):
    with open(vastavuseFail, 'r') as f:
        tüüpjuhtumid = len(f.readlines())
        print(f"Passing {tüüpjuhtumid} as number of classes")
        return tüüpjuhtumid

# Tokeniseerija ja baas mudel
tokeniseerija = RobertaTokenizer.from_pretrained("./Klassifitseerimine/est-roberta", local_files_only=True)
mudel = AutoModelForSequenceClassification.from_pretrained(
    "./Klassifitseerimine/est-roberta",
    num_labels=leiaTüüpjuhtumiteArv("id2label.txt")
)

# Lausest (ehk sündmuse kirjeldusest) jäetakse alles ainult esimesed 384 tokenit sest
# Vähendab vajalikku arvutust (BERTil piir 512, ~90.12% sündmustest mahub 384 tokeni sisse ehk tundus hea tasakaal võidetud kiiruse ja kaotatud info vahel)

# Funktsioon lause tokeniseerimiseks
def tokeniseeri(lause):
    return tokeniseerija(
        lause["text"],
        truncation=True,
        max_length=384
    )

tokeniseeritud_andmestik = andmestik.map(tokeniseeri, batched=True)
tokeniseeritud_andmestik = tokeniseeritud_andmestik.remove_columns(["text"])
tokeniseeritud_andmestik.set_format("torch")

train_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    save_strategy="epoch"
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokeniseerija,
    padding=True
)

trainer = Trainer(
    model=mudel,
    args=train_args,
    train_dataset=tokeniseeritud_andmestik["train"],
    eval_dataset=tokeniseeritud_andmestik["validation"],
    compute_metrics=None,
    data_collator=data_collator
)

trainer.train()

trainer.save_model("./Klassifitseerimine/mudelid/est-roberta" + str(mudeliNr))
