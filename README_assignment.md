Taylor Based Pruning on DistilBERT (SST2)

Aim

To apply Taylor-based pruning on the DistilBERT model using the Torch-Pruning library and observe the reduction in model size and computational cost.

Model

distilbert-base-uncased-finetuned-sst-2-english

Procedure

1. Loaded the pre-trained DistilBERT model.
2. Created sample input using the tokenizer.
3. Performed a forward pass through the model.
4. Computed Taylor importance using backpropagation.
5. Applied Taylor-based pruning.
6. Measured MACs and parameter count before and after pruning.

Results

Before Pruning

MACs       : 298.04 M
Parameters : 66.96 M

After Pruning

MACs       : 258.37 M
Parameters : 61.28 M

Observation

Taylor-based pruning reduced the computational cost and parameter count of the DistilBERT model.

Conclusion

The DistilBERT model was successfully pruned using Torch-Pruning with Taylor Importance. The pruning process reduced model complexity while maintaining functionality. 6y