import os
import re
import json
from xml.parsers.expat import model
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)


MODEL_NAME = "klue/bert-base"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DataSet
class KlueNliDataset(torch.utils.data.Dataset):

    def __init__(self, df):
        super().__init__()

        self.df = df

        # 라벨 이름 <-> 숫자 변환표. KLUE-NLI가 정한 순서를 그대로 따릅니다.
        self.label2idx = {"함의": 0, "중립": 1, "모순": 2}
        self.idx2label = {0: "함의", 1: "중립", 2: "모순"}

        self.n_classes = len(self.label2idx)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # idx번째 행에서 (전제, 가설, 라벨) 한 묶음을 꺼냅니다.
        # 07.1은 2개를 돌려줬지만 여기서는 3개입니다.
        row = self.df.iloc[idx]
        return row.premise, row.hypothesis, row.label


class KlueNliCollator:

    def __init__(self, tokenizer, max_length):
        # 07.1과 완전히 같습니다.
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, samples):
        # samples = [(전제, 가설, 라벨), (전제, 가설, 라벨), ...]
        # zip(*samples) 로 전제 묶음 / 가설 묶음 / 라벨 묶음 세 개로 분리합니다.
        premises, hypotheses, labels = zip(*samples)

        # 리스트 두 개를 넘기면 같은 인덱스끼리 짝지어 [CLS] A [SEP] B [SEP] 로 묶어 줍니다.
        # truncation=True 는 길이가 넘칠 때 긴 쪽부터 잘라 줍니다.
        inputs = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return_value = {
            "input_ids": inputs["input_ids"],            # 숫자로 바뀐 문장 쌍
            "token_type_ids": inputs["token_type_ids"],  # 전제=0, 가설=1  ← 07.1에는 없던 것
            "attention_mask": inputs["attention_mask"],  # 진짜 토큰 1, pad 0
            "labels": torch.tensor(labels, dtype=torch.long),
        }

        return return_value


def train_korean_bert():
    #df_tutorial = pd.DataFrame({
    #    "guid": ["tutorial_00", "tutorial_01"],
    #    "premise": ["힘들게 산 정상에 올라갔는데 안개 때문에 아무것도 안 보였다.", "힘들게 산 정상에 올라갔는데 안개 때문에 아무것도 안 보였다."],
    #    "hypothesis": ["산 정상에 올라갔다.", "산 정상에서 경치가 잘 보였다."],
    #    "label": [0, 2],  # 0=entailment(함의), 2=contradiction(모순)
    #})

    #dataset = KlueNliDataset(df_tutorial)
    #print(len(dataset))
    #print(dataset[0])
    #print(dataset[1])

    # Load Korean Bert tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    #inputs = tokenizer("Hello, my dog is cute", return_tensors="pt")
    #inputs = tokenizer("산 정상에 올라갔다.")
    #print(inputs)
    #inputs = tokenizer("경치가 잘 보였다.")
    #print(inputs)

    #sample = tokenizer("산 정상에 올라갔다.", "경치가 잘 보였다.")
    #print(sample)

    #test = tokenizer.convert_ids_to_tokens(sample["input_ids"])
    #print(test)

    #result_list = list(zip(tokenizer.convert_ids_to_tokens(sample["input_ids"]), sample["token_type_ids"]))
    #print(result_list)

    collator = KlueNliCollator(tokenizer, 128)

    #dataloader = torch.utils.data.DataLoader(
    #    dataset,
    #    batch_size=2,
    #    shuffle=True,
    #    collate_fn=collator,
    #)

    #for batch in dataloader:
    #    #print(batch)
    #    print(tokenizer.convert_ids_to_tokens(batch["input_ids"][0]))
    #    print(batch["token_type_ids"][0].tolist())

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,  # 함의/중립/모순. 07.1은 2였습니다
    )

    #output = model(input_ids=batch['input_ids'],
    #            token_type_ids=batch['token_type_ids'],
    #            attention_mask=batch['attention_mask'],
    #            labels=batch['labels'])

    #print(output.logits)
    
    #print(output.loss)

    # KLUE 벤치마크에서 nli 부분만 내려받습니다.
    # 처음 실행하면 다운로드가 일어나고, 이후에는 캐시에서 바로 읽습니다.
    raw_datasets = load_dataset("klue/klue", "nli")

    train_data_pandas = raw_datasets["train"].to_pandas()
    train_data_pandas.dropna(inplace=True)

    test_data_pandas = raw_datasets["validation"].to_pandas()
    test_data_pandas.dropna(inplace=True)

    train_dataset = KlueNliDataset(train_data_pandas)
    test_dataset = KlueNliDataset(test_data_pandas)

    training_args = TrainingArguments(
        output_dir=f"results/bert-nli",  # 학습 결과를 저장할 폴더 경로.
        per_device_train_batch_size=32,            # GPU/TPU 1개당 학습(batch) 크기
        per_device_eval_batch_size=256,            # 평가 시 GPU 1개당 배치 크기
        gradient_accumulation_steps=8,             # 학습 중 그래디언트 누적 스텝 수.
        eval_accumulation_steps=1,                 # 평가 중 그래디언트 누적 스텝 수.
        learning_rate=1e-4,                        # 옵티마이저의 학습률(learning rate).
        weight_decay=0.01,                         # overfitting 방지를 위해 L2 penalty 적용.
        max_grad_norm=5.0,                         # 그래디언트 클리핑(Gradient Clipping) 값.
        num_train_epochs=3,                        # 학습 데이터 전체를 몇 번 반복(epoch)할지 설정.
        lr_scheduler_type="linear",                # Learning Rate 스케줄러 유형.
        warmup_steps=500,                          # 학습 초반에 학습률을 서서히 올리는 단계 수.
        eval_strategy="epoch",                     # 평가(Evaluation) 실행 주기 설정.값: "no", "steps", "epoch"
        logging_strategy="epoch",                  # 로그 기록 주기.값: "no", "steps", "epoch".
        save_strategy="epoch",                     # 모델 저장 주기.값: "no", "steps", "epoch".
        save_total_limit=3,                        # 저장할 체크포인트 개수 제한. 초과 시 오래된 체크포인트부터 삭제.
        # bf16=True,                               # Half-precision(BFLOAT16) 훈련 활성화 여부
        # bf16_full_eval=True,                     # 평가(inference) 시에도 BFLOAT16을 사용할지 여부.
        fp16=True,                                 # Half-precision(16-bit) 훈련 활성화 여부
        fp16_full_eval=True,                       # 평가(inference) 시에도 FP16을 사용할지 여부.
        load_best_model_at_end=True,               # 학습 완료 후, 가장 좋은 성능의 모델을 자동으로 로드.
        report_to="none",                          # 로그를 어디로 보낼지 설정 ("none", "tensorboard", "wandb")
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=collator,
    )

    print(type(train_dataset))
    print(type(test_dataset))

    print("train len =", len(train_dataset))
    print("test len  =", len(test_dataset))

    #print("train[0] =", train_dataset[0])
    #print("train[1] =", train_dataset[1])

    #print("train[16242] =", train_dataset[16242])

    trainer.train()

def test_epoch(model, test_loader):
    model.eval()  # Set model to train mode

    epoch_loss = 0
    total_correct_cnt = 0
    total_sample_cnt = 0

    with torch.no_grad():
        for batch in tqdm(test_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            output = model(input_ids=input_ids,
                           attention_mask=attention_mask,
                           labels=labels)
            # print(output.loss)

            epoch_loss += output.loss.item()

            y_hat = torch.argmax(output.logits, -1)

            correct_cnt = torch.sum(labels == y_hat)
            sample_cnt = len(labels)

            total_correct_cnt += correct_cnt.item()
            total_sample_cnt += sample_cnt

    return total_correct_cnt, total_sample_cnt, epoch_loss / len(test_loader)

def validate_test():
    
    # Load Korean Bert tokenizer
    #tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    #collator = KlueNliCollator(tokenizer, 128)

    model_path = "results/bert-nli/checkpoint-294"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    collator = KlueNliCollator(tokenizer, 128)

    raw_datasets = load_dataset("klue/klue", "nli")

    test_data_pandas = raw_datasets["validation"].to_pandas()
    test_data_pandas.dropna(inplace=True)

    test_dataset = KlueNliDataset(test_data_pandas)

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collator,
    )
    print(len(test_loader))

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )
    model.to(device)
    model.eval()

    correct_cnt, total_cnt, loss = test_epoch(model, test_loader)

    print(f"Test Loss: {loss:.3f}")
    print(f"Test Acc: {correct_cnt / total_cnt:.3f}")
    print(f"Correct / Total: {correct_cnt} / {total_cnt}")

    #random test
    idx2label = {0: "함의", 1: "중립", 2: "모순"}

    print(test_data_pandas.columns)

    # 테스트 데이터에서 무작위 10건을 뽑아 실제 예측 결과를 눈으로 확인합니다.
    samples = test_data_pandas.sample(10)
    with torch.no_grad():
        # iterrows: 표를 한 행씩 (인덱스, 행) 으로 반복합니다.
        for i, row in samples.iterrows():
            premise = row.premise.strip()
            hypothesis = row.hypothesis.strip()

            if not premise or not hypothesis:
                continue

            x = tokenizer(
                premise,
                hypothesis,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)

            # **x : 딕셔너리를 키워드 인자로 펼쳐 넣는 파이썬 문법.
            # model(input_ids=..., attention_mask=...) 와 같습니다.
            logit = model(**x).logits[0]
            prob = F.softmax(logit, dim=-1)
            # |prob| = (batch_size, output_dim)

            y = prob.argmax(dim=-1)
            # |y| = (batch_size,)

            print(f"{idx2label[y.item()]}\t{prob[y].item():.4f}\t{premise} <======> {hypothesis}")


def infer():

    model_path = "results/bert-nli/checkpoint-294"

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )
    model.to(device)
    model.eval()

    #random test
    idx2label = {0: "함의", 1: "중립", 2: "모순"}

    while True:
        premise = str(input("premise input> "))
        if len(premise) == 0:  # 아무것도 입력하지 않으면 중단
            break

        hypothesis = str(input("hypothesis input> "))
        if len(hypothesis) == 0:  # 아무것도 입력하지 않으면 중단
            break

        x = tokenizer(
            premise,
            hypothesis,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)

        logit = model(**x).logits[0]
        prob = F.softmax(logit, dim=-1)
        # |prob| = (batch_size, output_dim)

        y = prob.argmax(dim=-1)
        # |y| = (batch_size,)

        print(f"{idx2label[y.item()]}\t{prob[y].item():.4f}\t{premise} <======> {hypothesis}")


if __name__ == '__main__':
    #train_korean_bert()
    validate_test()
    #infer()


