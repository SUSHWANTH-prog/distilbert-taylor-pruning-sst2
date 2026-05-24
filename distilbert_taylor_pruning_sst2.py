from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch_pruning as tp

model_name = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

encoded = tokenizer("This movie is very good", return_tensors="pt")

inputs = {
    "input_ids": encoded["input_ids"],
    "attention_mask": encoded["attention_mask"],
}

outputs = model(**inputs)
loss = outputs.logits.sum()
loss.backward()

base_macs, base_params = tp.utils.count_ops_and_params(model, inputs)

ignored_layers = [
    model.distilbert.embeddings.word_embeddings,
    model.distilbert.embeddings.position_embeddings,
    model.pre_classifier,
    model.classifier,
]

for layer in model.distilbert.transformer.layer:
    ignored_layers.append(layer.attention.q_lin)
    ignored_layers.append(layer.attention.k_lin)
    ignored_layers.append(layer.attention.v_lin)
    ignored_layers.append(layer.attention.out_lin)
    ignored_layers.append(layer.ffn.lin2)

importance = tp.importance.TaylorImportance()

pruner = tp.pruner.BasePruner(
    model,
    inputs,
    importance=importance,
    global_pruning=False,
    iterative_steps=1,
    pruning_ratio=0.20,
    ignored_layers=ignored_layers,
    output_transform=lambda out: out.logits.sum(),
)

for group in pruner.step(interactive=True):
    group.prune()

outputs = model(**inputs)

pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, inputs)

print("=" * 50)
print("MODEL:", model_name)
print("TASK : SST2")
print("METHOD: Taylor-based pruning using Torch-Pruning")
print("=" * 50)

print("Before Pruning")
print(f"MACs       : {base_macs / 1e6:.2f} M")
print(f"Parameters : {base_params / 1e6:.2f} M")

print()
print("After Pruning")
print(f"MACs       : {pruned_macs / 1e6:.2f} M")
print(f"Parameters : {pruned_params / 1e6:.2f} M")