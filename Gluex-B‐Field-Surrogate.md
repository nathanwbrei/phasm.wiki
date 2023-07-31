This page tries to summarize all efforts that were made to train a simple MLP in PyTorch, for modelling the GlueX magnetic field. 

# Software
Currently, all scripts needed to train and evaluate the surrogate are available in this branch:
```
git clone -b 42-upload-mfield-surrogate-scripts https://github.com/nathanwbrei/phasm.git
(this might change after merging)
```
Enter the top directory:
```
cd phasm
```
and navigate to the magnetic field surrogate:
```
cd python/Torch_MField_Surrogate
```
There, you will find two folders:
1. HPO
2. UQ

Both will be explained in the following.
# Hyper Parameter Optimization - HPO
Entering the first folder:
```
cd HPO
```
and executing:
```
python find_mfield_surrogate.py
```
will run the optuna hyper parameter optimization algorithm (https://optuna.org) on the magnetic field surrogate. Once the program has finished, you may want to analyze the resulting data. This is done via:
```
python analyze_hpo_runs.py
```
## Results
If nothing crashes, you should see a folder called: 
```
test_mfield_hpo
```
which contains the hpo results as well as some monitoring plots.
i) Optimization History
![hpo_history](https://github.com/nathanwbrei/phasm/assets/19531538/2fe6f4d0-72d5-428a-9dcc-eeecf1574a09)

ii) Hyper Parameter Importance
![hpo_param_importance](https://github.com/nathanwbrei/phasm/assets/19531538/d3a258c3-0443-4cfc-832c-b0298cd375a6)

iii) Model Comparison
![residual_comparison](https://github.com/nathanwbrei/phasm/assets/19531538/400612b5-6f63-4a32-88af-5740e2600018)

## Under the Hood
The script:
```
find_mfield_surrogate.py
```
uses optuna to scan the MLP hyper parameters in a smart way. mlflow (https://mlflow.org/) is running in parallel and recording every hyper parameter and the corresponding performance metrics. This way, one can efficiently optimize the model while keeping track of all models. 

The analysis script:
```
analyze_hpo_runs.py
```
picks the 5 best and the worst models, trains them for a few more epochs and compares their performance. 

# Uncertainty Quantification - UQ
The second folder in the 'Torch_MField_Surrogate' folder is 'UQ' which contains two scripts:
1. run_uq_model.py	
2. run_ensemble.py

## The MC Dropout Approach
The first scripts trains a single model which has the following architecture:
[bfield_surrogate_uq.pdf](https://github.com/nathanwbrei/phasm/files/12219336/bfield_surrogate_uq.pdf)

Each hidden layer is equipped with an MC dropout layer. The dropout rate is global (i.e. the same for each dropout layer) and a trainable parameter. The design of this model was taken from Malachi Schram and Kishansingh Rajput. The dropout layers are active during the training and evaluation phase which means that the model predictions comes with its own uncertainty: sigma_model. The loss function is then given by:
```
loss ~ (y_pred - y_true)^2 / sigma_model^2 + log(sigma_model)
```
where:
```
y_pred = y_pred_mean + N(0,sigma_model)
y_pred_mean = mean(y_hat)
sigma_model = std(y_hat)
y_hat = sum_{i=1}^N model(x) (N = number of calls)
```
To train the MC dropout model, run:
```
python run_uq_model.py
```

## The Ensemble Approach
Here, N MLP models without dropout are individually initialized and trained simultaneously. The loss function is the same as quoted above, but N denotes the ensemble size. The MLP ensemble is trained via:
```
python run_ensemble.py
```

## Results
The plot below shows the extracted model uncertainty as a function of the B-Field component and for different ensemble sizes / model calls.
![sigma_comparison](https://github.com/nathanwbrei/phasm/assets/19531538/da7ed6dc-4d84-49da-a879-00bb1e97c9bf)

Both methods yield similar results and one can nicely see that the model is less certain on Bz which reflects the nature of the magnetic field.


