Each column has difference scales. If there are features on different scales, then model training will be unstable, which is not what we expect. To solve this problem, we use Batch Normalization (BN).



`Tensor.mean(dim=0)`

`Tensor.var(dim=0, correction=0)` -&gt; `correction=0` for training, `correction=1` for inference.



`gamma`, `beta`: trainable parameters

`eps`, `momentum`: hyperparameters