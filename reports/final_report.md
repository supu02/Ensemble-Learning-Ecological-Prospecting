---
header-includes:
  - \usepackage[margin=1in]{geometry}
  - \usepackage{graphicx}
  - \usepackage{placeins}
  - \usepackage{needspace}
  - \usepackage{titlesec}
  - \usepackage{enumitem}
  - \usepackage{longtable}
  - \setlength{\parindent}{1.1em}
  - \setlength{\parskip}{0.25em}
  - \setlength{\topsep}{0.2em}
  - \setlength{\partopsep}{0pt}
  - \setlist{itemsep=0.2em, topsep=0.25em, partopsep=0pt, parsep=0pt}
  - \titlespacing*{\section}{0pt}{1.0em}{0.35em}
  - \titlespacing*{\subsection}{0pt}{0.75em}{0.25em}
  - \titlespacing*{\subsubsection}{0pt}{0.55em}{0.15em}
  - \setlength{\LTpre}{0.35em}
  - \setlength{\LTpost}{0.35em}
  - \setlength{\textfloatsep}{0.7em}
  - \setlength{\floatsep}{0.7em}
  - \setlength{\intextsep}{0.7em}
  - \raggedbottom
---

# Ensemble Learning for Forest Cover Type Classification

## 1. Introduction

This project looked at ensemble learning on the Forest CoverType dataset, which is a multiclass classification problem with a clear imbalance problem. I compared a single Decision Tree baseline with Bagging, Random Forest, AdaBoost, and Gradient Boosting. The goal was to predict forest cover type from cartographic features such as elevation, slope, hillshade, distance measures, wilderness areas, and soil types.

The ensemble models were usually better than the single tree, but not in exactly the same way. Bagging gave the strongest rare-class performance overall and also had the best result on the main held-out multiclass split. Random Forest was very close on the multiclass results and looked like the strongest overall choice for the main task once the cross-validation results were included too. AdaBoost was clearly the weakest model, especially on the smallest classes.

The dataset is highly imbalanced, with Cottonwood/Willow and Aspen much rarer than the largest classes. Because of that, I did not want to rely on accuracy alone, so I also looked at macro F1 and separate rare-class experiments.

## 2. Dataset

The Forest CoverType dataset contains cartographic information for forested areas and a seven-class target. In this project, the dataset had 581,012 observations and 54 input features, plus the target label. The features included 10 continuous terrain variables, 4 wilderness area indicators, and 40 soil type indicators.

The seven target classes were Spruce/Fir, Lodgepole Pine, Ponderosa Pine, Cottonwood/Willow, Aspen, Douglas-fir, and Krummholz. The class counts are listed below, and Figure 1 shows the same distribution visually.

| Cover Type | Count | Percent |
| --- | ---: | ---: |
| Spruce/Fir | 211,840 | 36.46% |
| Lodgepole Pine | 283,301 | 48.76% |
| Ponderosa Pine | 35,754 | 6.15% |
| Cottonwood/Willow | 2,747 | 0.47% |
| Aspen | 9,493 | 1.63% |
| Douglas-fir | 17,367 | 2.99% |
| Krummholz | 20,510 | 3.53% |

<div align="center">
  <img src="../figures/class_distribution.png" alt="Class distribution" width="78%">
</div>

```{=latex}
{\centering\includegraphics[width=0.78\linewidth]{../figures/class_distribution.png}\par}
\vspace{-0.55em}
```

*Figure 1. Class distribution by cover type*

Figure 1 shows the strong skew toward Lodgepole Pine and Spruce/Fir, with Cottonwood/Willow and Aspen much smaller.

## 3. Preprocessing

Preprocessing was fairly light because the dataset was already in good shape. The data were loaded from a local CSV file, the features were checked against the expected schema, and the target column `Cover_Type` was used directly. Missing value imputation was not needed because the project data file had no missing values.

For the main multiclass experiments, an 80/20 train-test split with `random_state = 42` was used. That produced 464,809 training samples and 116,203 test samples. The features were not standardized or normalized because all models were tree-based.

For the rare-class experiments, the multiclass target was converted into binary one-vs-rest labels for Aspen and Cottonwood/Willow. Stratified train-test splits were used so the positive class remained represented in both the training and testing sets. Class-weighted versions of the Decision Tree, Bagging, and Random Forest models were also tested.

## 4. Models

Five classifiers were compared:

1. Decision Tree
2. Bagging
3. Random Forest
4. AdaBoost
5. Gradient Boosting

The Decision Tree served as the single-model baseline. Bagging used 50 bootstrapped decision trees. Random Forest used 100 trees and random feature selection at splits. AdaBoost used 50 estimators, and Gradient Boosting used 100 estimators. For the class-weighting analysis, balanced class weights were used in the Decision Tree and Random Forest settings, and the Bagging model inherited a balanced Decision Tree base estimator.

These models represent different ways of building ensembles. Bagging and Random Forest mainly reduce variance, while boosting builds learners sequentially. That made them a useful group to compare on this dataset.

## 5. Experimental Tasks

The project was organized into several connected tasks:

1. A seven-class multiclass classification task using all five models.
2. A 5-fold cross-validation comparison using accuracy and macro F1.
3. Confusion matrix analysis to see which cover types were being mixed up.
4. Binary one-vs-rest experiments for Aspen vs Rest and Cottonwood/Willow vs Rest.
5. Class weighting experiments for the rare-class binary tasks.
6. Feature importance analysis for the main multiclass models and rare-class binary models.
7. Learning curve analysis to see how model performance changed as training size increased.

Taken together, these tasks were meant to show more than just one headline score. I wanted to compare overall performance, rare-class behavior, stability across folds, and how the models changed as the training set grew. A fuller hyperparameter sensitivity study was not part of the saved outputs, so I treat that later as future work rather than as a finished experiment.

## 6. Evaluation Metrics

For the multiclass task, the reported metrics were accuracy, macro precision, macro recall, macro F1, and weighted F1.

For the binary one-vs-rest tasks, the reported metrics were accuracy, precision, recall, F1, ROC curves, and AUC.

## 7. Results

### Multiclass Model Performance

The main multiclass test results are summarized in Table 1.

**Table 1. Multiclass Test Results**

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.939 | 0.902 | 0.901 | 0.902 | 0.939 |
| Bagging | 0.967 | 0.951 | 0.932 | 0.941 | 0.967 |
| Random Forest | 0.955 | 0.946 | 0.907 | 0.925 | 0.955 |
| AdaBoost | 0.589 | 0.333 | 0.337 | 0.304 | 0.578 |
| Gradient Boosting | 0.773 | 0.765 | 0.649 | 0.685 | 0.769 |

Bagging had the highest test accuracy (0.967), followed by Random Forest (0.955) and Decision Tree (0.939). It also had the highest macro F1 on this held-out split (0.941). Gradient Boosting was clearly lower, and AdaBoost performed poorly overall.

The class-level results were a bit more mixed than the overall table. Bagging handled the rare classes best overall in the multiclass setting, but the Decision Tree was still competitive on Aspen recall. Random Forest was also strong, especially on Cottonwood/Willow, but it was not the clear winner on every rare-class metric.

**Table 1b. Rare-Class Recall in the Multiclass Setting**

| Model | Cottonwood/Willow Recall | Aspen Recall |
| --- | ---: | ---: |
| Decision Tree | 0.823 | 0.826 |
| Bagging | 0.867 | 0.848 |
| Random Forest | 0.848 | 0.770 |
| AdaBoost | 0.000 | 0.000 |
| Gradient Boosting | 0.726 | 0.243 |

Table 1b makes the rare-class pattern clearer. Bagging had the highest recall for both rare classes in the multiclass task. Random Forest remained strong on Cottonwood/Willow, while the Decision Tree was still quite competitive on Aspen recall. AdaBoost failed completely on both rare classes in this setting.

### Cross-Validation Results

Five-fold cross-validation was used to check whether the same pattern held beyond a single test split. Table 2 shows the summary.

**Table 2. Cross-Validation Results**

| Model | Accuracy Mean | Accuracy Std | Macro F1 Mean | Macro F1 Std |
| --- | ---: | ---: | ---: | ---: |
| Decision Tree | 0.558 | 0.034 | 0.586 | 0.038 |
| Bagging | 0.571 | 0.044 | 0.630 | 0.052 |
| Random Forest | 0.595 | 0.036 | 0.643 | 0.030 |
| AdaBoost | 0.643 | 0.065 | 0.302 | 0.065 |
| Gradient Boosting | 0.603 | 0.044 | 0.522 | 0.034 |

Cross-validation gave a slightly different picture from the single train-test split. AdaBoost had the highest mean accuracy (0.643) but the lowest mean macro F1 (0.302), which fits with how badly it handled the minority classes. Random Forest had the best mean macro F1 (0.643) with low variability, and Bagging was still clearly better than the single Decision Tree on macro F1.

<div align="center">
  <img src="../figures/bagging_confusion_matrix.png" alt="Bagging confusion matrix" width="72%">
</div>

```{=latex}
{\centering\includegraphics[width=0.72\linewidth]{../figures/bagging_confusion_matrix.png}\par}
\vspace{-0.55em}
```

*Figure 2. Bagging confusion matrix*

Bagging kept a strong diagonal, including the rarer classes.

<div align="center">
  <img src="../figures/random_forest_confusion_matrix.png" alt="Random Forest confusion matrix" width="72%">
</div>

```{=latex}
{\centering\includegraphics[width=0.72\linewidth]{../figures/random_forest_confusion_matrix.png}\par}
\vspace{-0.55em}
```

*Figure 3. Random Forest confusion matrix*

Random Forest showed a similarly strong pattern, with less confusion around Aspen and Cottonwood/Willow than the weaker models.

```{=latex}
\FloatBarrier
\newpage
```

<div align="center">
  <img src="../figures/adaboost_confusion_matrix.png" alt="AdaBoost confusion matrix" width="72%">
</div>

```{=latex}
{\centering\includegraphics[width=0.72\linewidth]{../figures/adaboost_confusion_matrix.png}\par}
\vspace{-0.55em}
```

*Figure 4. AdaBoost confusion matrix*

AdaBoost showed heavy confusion on the minority classes, especially Aspen and Cottonwood/Willow.

```{=latex}
\FloatBarrier
\newpage
```

<div align="center">
  <img src="../figures/cross_validation_comparison.png" alt="Cross-validation comparison" width="68%">
</div>

```{=latex}
{\centering\includegraphics[width=0.68\linewidth]{../figures/cross_validation_comparison.png}\par}
\vspace{-0.55em}
```

*Figure 5. Cross-validation comparison*

Macro F1 separated the models more clearly than accuracy, especially for AdaBoost.

Figures 2 through 5 show that Cottonwood/Willow and Aspen were the hardest classes. Bagging handled them best overall, Random Forest remained strong, and the Decision Tree still stayed competitive on Aspen even though it was weaker than the top ensembles overall.

## 8. Additional Analysis

### Binary One-vs-Rest Experiments

Two binary one-vs-rest tasks were also run: Aspen vs Rest and Cottonwood/Willow vs Rest.

```{=latex}
\Needspace{10\baselineskip}
```

#### Aspen vs Rest

```{=latex}
\par\noindent\textbf{Table 3. Aspen vs Rest Results}\par
```

| Model | Recall | F1 | AUC |
| --- | ---: | ---: | ---: |
| Decision Tree | 0.820 | 0.826 | 0.909 |
| Bagging | 0.821 | 0.871 | 0.996 |
| Random Forest | 0.709 | 0.811 | 0.998 |
| AdaBoost | 0.000 | 0.000 | 0.920 |
| Gradient Boosting | 0.238 | 0.365 | 0.969 |

For Aspen vs Rest, Bagging had the best F1, while Random Forest had the highest AUC. So Random Forest ranked Aspen cases very well, but Bagging gave the stronger default-threshold classification. The Decision Tree was also still competitive here on recall, even though its F1 stayed below Bagging. AdaBoost again performed poorly.

```{=latex}
\Needspace{10\baselineskip}
```

#### Cottonwood/Willow vs Rest

```{=latex}
\par\noindent\textbf{Table 4. Cottonwood/Willow vs Rest Results}\par
```

| Model | Recall | F1 | AUC |
| --- | ---: | ---: | ---: |
| Decision Tree | 0.829 | 0.826 | 0.914 |
| Bagging | 0.849 | 0.871 | 0.993 |
| Random Forest | 0.816 | 0.864 | 0.999 |
| AdaBoost | 0.546 | 0.630 | 0.998 |
| Gradient Boosting | 0.718 | 0.762 | 0.998 |

Cottonwood/Willow vs Rest was also difficult. Several models had very high AUC values, but Bagging gave the best default-threshold balance, with Random Forest close behind.

<div align="center">
  <img src="../figures/ovr_aspen_roc_curve.png" alt="Aspen vs Rest ROC curve" width="64%">
</div>

```{=latex}
{\centering\includegraphics[width=0.64\linewidth]{../figures/ovr_aspen_roc_curve.png}\par}
\vspace{-0.55em}
```

*Figure 6. Aspen vs Rest ROC curve*

Aspen remained learnable, and ranking performance separated the models clearly.

<div align="center">
  <img src="../figures/ovr_cottonwood_willow_roc_curve.png" alt="Cottonwood/Willow vs Rest ROC curve" width="64%">
</div>

```{=latex}
{\centering\includegraphics[width=0.64\linewidth]{../figures/ovr_cottonwood_willow_roc_curve.png}\par}
\vspace{-0.55em}
```

*Figure 7. Cottonwood/Willow vs Rest ROC curve*

Cottonwood/Willow remained harder, even though several models achieved strong ranking performance.

Taken together, Tables 3 and 4 show a clear split between ranking and thresholded classification. Random Forest had the strongest AUC on both rare-class tasks, but Bagging gave the best F1 on both of them. For the default threshold used here, Bagging was the strongest rare-class model overall.

### Class Weighting

Class weighting was also tested for the rare-class binary tasks. The Aspen results improved slightly for Bagging and Random Forest, but the Cottonwood/Willow results did not improve in the same way.

**Table 5. Class-Weighting Results for the Rare-Class Tasks**

```{=latex}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{llrrrr}
\hline
Target & Model & Norm. Rec. & Bal. Rec. & Norm. F1 & Bal. F1 \\
\hline
Aspen & Decision Tree & 0.820 & 0.813 & 0.826 & 0.831 \\
 & Bagging & 0.821 & 0.825 & 0.871 & 0.878 \\
 & Random Forest & 0.709 & 0.728 & 0.811 & 0.821 \\
\hline
Cottonwood/\allowbreak Willow & Decision Tree & 0.829 & 0.796 & 0.826 & 0.821 \\
 & Bagging & 0.849 & 0.827 & 0.871 & 0.862 \\
 & Random Forest & 0.816 & 0.807 & 0.864 & 0.857 \\
\hline
\end{tabular}
\end{center}
```

Table 5 shows the effect more clearly. For Aspen, weighted Bagging improved F1 from 0.871 to 0.878, and weighted Random Forest improved both recall and F1. The weighted Decision Tree had a very small F1 gain, but its recall dropped slightly. For Cottonwood/Willow, all three weighted models lost recall and F1. Simple class weighting was therefore not a general fix for the rare-class problem in this project.

```{=latex}
\FloatBarrier
```

### Feature Importance

The feature importance patterns were fairly consistent. Elevation was one of the most important predictors across models. Hillshade, soil indicators, and distance-based features such as roadways, hydrology, and fire points also mattered.

Random Forest and Bagging spread importance more evenly, while Gradient Boosting relied more heavily on Elevation. In the rare-class tables, hydrology distance features and some soil variables became more important. For example, the Cottonwood/Willow Random Forest ranking highlighted hydrology distance features and `Soil_Type3`, while the Aspen models also relied more on hydrology distances and hillshade variables.

<div align="center">
  <img src="../figures/decision_tree_feature_importance.png" alt="Decision Tree feature importance" width="74%">
</div>

```{=latex}
{\centering\includegraphics[width=0.74\linewidth]{../figures/decision_tree_feature_importance.png}\par}
\vspace{-0.55em}
```

*Figure 8. Decision Tree feature importance*

The Decision Tree placed heavy weight on elevation and distance-based terrain variables.

<div align="center">
  <img src="../figures/bagging_feature_importance.png" alt="Bagging feature importance" width="74%">
</div>

```{=latex}
{\centering\includegraphics[width=0.74\linewidth]{../figures/bagging_feature_importance.png}\par}
\vspace{-0.55em}
```

*Figure 9. Bagging feature importance*

Bagging spread importance across several strong predictors rather than one or two dominant variables.

<div align="center">
  <img src="../figures/random_forest_feature_importance.png" alt="Random Forest feature importance" width="74%">
</div>

```{=latex}
{\centering\includegraphics[width=0.74\linewidth]{../figures/random_forest_feature_importance.png}\par}
\vspace{-0.55em}
```

*Figure 10. Random Forest feature importance*

Random Forest used a broad mix of elevation, roadways, fire points, hydrology, and hillshade variables.

<div align="center">
  <img src="../figures/gradient_boosting_feature_importance.png" alt="Gradient Boosting feature importance" width="74%">
</div>

```{=latex}
{\centering\includegraphics[width=0.74\linewidth]{../figures/gradient_boosting_feature_importance.png}\par}
\vspace{-0.55em}
```

*Figure 11. Gradient Boosting feature importance*

Gradient Boosting was much more dominated by elevation than the tree-bagging models.

Figures 8 through 11 show the same broad pattern: elevation remained important, but the stronger tree ensembles distributed importance more broadly than Gradient Boosting.

```{=latex}
\FloatBarrier
```

### Learning Curves

The learning curves were consistent with the final ranking. Decision Tree improved from 0.826 accuracy and 0.743 macro F1 at 10% of the training data to 0.939 and 0.902 at 100%, but most of that gain had already happened by about 50% to 75% of the data. Bagging rose from 0.891 and 0.821 to 0.967 and 0.941, and Random Forest rose from 0.878 and 0.796 to 0.955 and 0.925, with steadier gains across the full range. Gradient Boosting changed very little, moving only from 0.769 and 0.663 to 0.773 and 0.685.

At 100% of the training data, the gap between Bagging and Gradient Boosting was about 0.194 in accuracy but about 0.256 in macro F1.

<div align="center">
  <img src="../figures/learning_curve_accuracy.png" alt="Learning curve accuracy" width="72%">
</div>

```{=latex}
{\centering\includegraphics[width=0.72\linewidth]{../figures/learning_curve_accuracy.png}\par}
\vspace{-0.55em}
```

*Figure 12. Learning curves for accuracy*

Bagging and Random Forest climbed steadily, while Gradient Boosting stayed close to flat.

```{=latex}
\Needspace{16\baselineskip}
```

<div align="center">
  <img src="../figures/learning_curve_macro_f1.png" alt="Learning curve macro F1" width="72%">
</div>

```{=latex}
{\centering\includegraphics[width=0.72\linewidth]{../figures/learning_curve_macro_f1.png}\par}
\vspace{-0.55em}
```

*Figure 13. Learning curves for macro F1*

The separation is wider here than in the accuracy plot, especially between the stronger ensembles and Gradient Boosting.

### Hyperparameter Sensitivity

Hyperparameter sensitivity should be treated as future work rather than as a completed experiment. No search table, comparison grid, or sensitivity plot was saved with the final outputs, so there is not enough evidence here to make a stronger claim.

## 9. Discussion

### Comparing the Models

The five models separated into fairly clear groups. Bagging led the main held-out test table and was the strongest rare-class model overall in the one-vs-rest experiments. Random Forest made the strongest overall case on the main task once the cross-validation results and its consistently strong multiclass performance were taken into account. Decision Tree remained a solid baseline, and it stayed competitive on Aspen recall in the multiclass setting even though it was still behind the top ensembles overall. Gradient Boosting was weaker than the top two, and AdaBoost was the weakest overall.

### Why Macro F1 Was More Useful Than Accuracy

AdaBoost is the clearest example: it reached 0.643 mean cross-validation accuracy but only 0.302 mean macro F1, while also missing Aspen and Cottonwood/Willow entirely in the multiclass setting.

### Why Rare-Class Detection Was Difficult

Rare-class detection remained difficult because the imbalance was extreme, the smaller classes likely overlapped with larger neighboring classes, and high AUC did not always translate into strong recall or F1 at the default threshold. Random Forest is a good example of that: it had the best AUC on both rare-class tasks but not the best F1. Class weighting helped Aspen a little in some models but did little for Cottonwood/Willow and sometimes made it slightly worse, which suggests that feature overlap mattered as much as class frequency.

### Why Random Forest Was Probably the Strongest Overall Model

Even though Bagging had higher held-out multiclass accuracy and macro F1, Random Forest still looks like the strongest overall model for the main seven-class task because it stayed close on the held-out results while also giving the best cross-validation macro F1. Bagging clearly deserves credit for winning the single-split test table and for being the best rare-class model overall in the binary follow-up experiments. So the fairest summary is that Bagging was strongest on the rare classes overall, while Random Forest made the strongest overall case across the main task.

### Why AdaBoost Failed So Badly on Minority Classes

AdaBoost failed badly on the minority classes in the multiclass setting, predicting zero Aspen and zero Cottonwood/Willow samples correctly. Under this imbalance and the default boosting setup, the model appears to have learned boundaries dominated by the larger classes. Its binary AUC values were sometimes less poor, but the hard predictions remained weak, so it was not a reliable rare-class detector at the default threshold.

### Ecological Prospecting and Environmental Decision Making

This project connects naturally to ecological prospecting and environmental decision making. In practice, a model like this could help narrow likely cover-type locations before field visits. That is relevant for habitat monitoring, restoration planning, wildfire risk work, riparian zone management, and land-use decisions.

Missing a rare Cottonwood/Willow or Aspen area may matter more than a small drop in overall accuracy because those classes can be ecologically important and spatially limited. A model that performs well only on the dominant forest types is therefore not automatically the best environmental model.

### Limitations

The project still had some clear limitations:

- The dataset was severely imbalanced, which made the rare classes hard to learn and hard to evaluate fairly.
- Rare-class detection remained difficult even after one-vs-rest reformulation and class weighting.
- Ensemble methods, especially Bagging and Random Forest, were more computationally expensive than a single Decision Tree.
- The work only used one dataset, so the conclusions should not be generalized too broadly without testing on other ecological datasets.
- Future work could include calibration analysis, spatial visualization of predictions, feature-importance stability across random seeds, threshold tuning, and testing on additional ecological or land-cover datasets.

## 10. Conclusion

Ensemble methods were generally more effective than a single Decision Tree for this forest cover type problem. Bagging produced the best single train-test split and was the strongest rare-class model overall in the one-vs-rest experiments. Random Forest came very close on the held-out multiclass results and made the strongest overall case across the main task because it combined strong test performance with the best cross-validation macro F1.

Accuracy on its own did not describe the dataset very well. AdaBoost looked especially weak once the minority classes were taken seriously, while Bagging and Random Forest remained much more reliable. The Decision Tree was still a useful baseline and stayed competitive on Aspen recall in the multiclass setting. Overall, I would summarize the project this way: Bagging was strongest on the rare classes, while Random Forest was the strongest overall model for the main multiclass task.

## 11. References

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture, 24*(3), 131-151.

Breiman, L. (1996). Bagging predictors. *Machine Learning, 24*(2), 123-140.

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.

Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.

Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences, 55*(1), 119-139.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics, 29*(5), 1189-1232.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
