from transformers import TrainingArguments, AutoModelForSequenceClassification, Trainer, RobertaTokenizer, DataCollatorWithPadding
from datasets import load_dataset

# Funktsioon leiab tüüpjuhtumite arvu 
def leiaTüüpjuhtumiteArv(vastavuseFail):
    with open(vastavuseFail, 'r') as f:
        tüüpjuhtumid = len(f.readlines())
        print(f"Passing {tüüpjuhtumid} as number of classes")
        return tüüpjuhtumid
        
# Funktsioon lause tokeniseerimiseks
def tokeniseeri(lause):
    return tokeniseerija(
        lause["text"],
        truncation=True,
        max_length=384
    )


train_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    save_strategy="epoch"
)

tokeniseerija = RobertaTokenizer.from_pretrained("./Klassifitseerimine/est-roberta", local_files_only=True)
data_collator = DataCollatorWithPadding(
    tokenizer=tokeniseerija,
    padding=True
)

# Esimene tase -> eristame oht ja tulekahju
üld_andmestik = load_dataset("csv", data_files={
    "train": "./MitmeTasemeline/yld_train.csv",
    "validation": "./MitmeTasemeline/yld_valid.csv"},
    delimiter=";",
    encoding="utf-8",
    on_bad_lines="skip"
)


mudel = AutoModelForSequenceClassification.from_pretrained(
    "./Klassifitseerimine/est-roberta",
    num_labels=leiaTüüpjuhtumiteArv("./MitmeTasemeline/yld_id2label.txt")
)

tokeniseeritud_andmestik = üld_andmestik.map(tokeniseeri, batched=True)
tokeniseeritud_andmestik = tokeniseeritud_andmestik.remove_columns(["text"])
tokeniseeritud_andmestik.set_format("torch")

trainer = Trainer(
   model=mudel,
    args=train_args,
    train_dataset=tokeniseeritud_andmestik["train"],
    eval_dataset=tokeniseeritud_andmestik["validation"],
    compute_metrics=None,
    data_collator=data_collator
)

trainer.train()
trainer.save_model("./MitmeTasemeline/mudelid/est-roberta-yld")


# Teine tase -> klassifitseerime ohu
oht_andmestik = load_dataset("csv", data_files={
    "train": "./MitmeTasemeline/oht_train.csv",
    "validation": "./MitmeTasemeline/oht_valid.csv"},
    delimiter=";",
    encoding="utf-8",
    on_bad_lines="skip"
)

mudel = AutoModelForSequenceClassification.from_pretrained(
    "./Klassifitseerimine/est-roberta",
    num_labels=leiaTüüpjuhtumiteArv("./MitmeTasemeline/oht_id2label.txt")
)

tokeniseeritud_andmestik = oht_andmestik.map(tokeniseeri, batched=True)
tokeniseeritud_andmestik = tokeniseeritud_andmestik.remove_columns(["text"])
tokeniseeritud_andmestik.set_format("torch")

trainer = Trainer(
    model=mudel,
    args=train_args,
    train_dataset=tokeniseeritud_andmestik["train"],
    eval_dataset=tokeniseeritud_andmestik["validation"],
    compute_metrics=None,
    data_collator=data_collator
)

trainer.train()
trainer.save_model("./MitmeTasemeline/mudelid/est-roberta-oht")

# Teine tase -> klassifitseerime tulekahju
tk_andmestik = load_dataset("csv", data_files={
    "train": "./MitmeTasemeline/tk_train.csv",
    "validation": "./MitmeTasemeline/tk_valid.csv"},
    delimiter=";",
    encoding="utf-8",
    on_bad_lines="skip"
)

mudel = AutoModelForSequenceClassification.from_pretrained(
    "./Klassifitseerimine/est-roberta",
    num_labels=leiaTüüpjuhtumiteArv("./MitmeTasemeline/tulekahju_id2label.txt")
)

tokeniseeritud_andmestik = tk_andmestik.map(tokeniseeri, batched=True)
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
trainer.save_model("./MitmeTasemeline/mudelid/est-roberta-tk")
