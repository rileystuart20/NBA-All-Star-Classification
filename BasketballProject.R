setwd("C:/Users/rstua/Downloads/NBA Project")
NBA <- read.csv("NBAStats-AllStar.csv")

library(dplyr)
library(MASS)
library(rpart)
library(rpart.plot)
library(ggplot2)
library(cowplot)
library(randomForest)
library(caret)
library(reshape2)

#install.packages("caret")

colnames(NBA)
set.seed(42)


# Num of AllStars 1 vs Non Allstars 0
table(NBA$AllStar)


#predictor set
vars <- c("PTS","AST","TRB","STL","BLK","TOV","PF","FG.","X3P.","FT.") 
NBA_model <- NBA %>%
  dplyr::select(AllStar, all_of(vars)) %>%
  na.omit()

NBA_model$AllStar <- factor(NBA_model$AllStar,
                            levels = c(0,1),
                            labels = c("No","Yes"))
  
#---------------kfold--------------   cv = cross validation
control <- trainControl(method="cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary)
trainIndex <- createDataPartition(NBA_model$AllStar, p = 0.8, list = FALSE)
trainData <- NBA_model[trainIndex, ]
testData  <- NBA_model[-trainIndex, ]


#-------------Logistic Regression---------------


#in report mention using stepwise AIC to choose the final model
#full <- glm(AllStar ~ ., family = binomial, data = NBA_model)
#(step <- stepAIC(full, direction = "both", trace = TRUE))
#summary(step)
#formula(step)
#AIC(step)


#FinalModel <- glm(AllStar~ BLK + STL + AST + TRB + PTS, family = binomial,data = NBA)


glm_cv <- train(
  data = NBA_model,
  AllStar ~ BLK + STL + AST + TRB + PTS,
  family="binomial",
  method="glm",
  metric="ROC",
  trControl = control
)

# sensitivity vs specificity
probs <- predict(glm_cv, testData, type = "prob")[,"Yes"]
preds <- ifelse(probs >= 0.25, "Yes", "No")
preds <- factor(preds, levels=c("No","Yes"))
confusionMatrix(preds, testData$AllStar, positive = "Yes")


summary(glm_cv$finalModel)

probs <- predict(glm_cv$finalModel, NBA_model, type = "response")
head(probs)
coef(glm_cv$finalModel)

#use this for writing out the paper
#make sure its cv 
oddsRatio <- exp(coef(glm_cv$finalModel))
oddsRatio


#----------Tree Making!!!------------



#treeTRBX_cv <- train(
  #AllStar~ BLK + STL + AST  + PTS,
  #data = NBA_model,
  #method = "rpart",
  #trControl = control,
  #tuneLength = 10,
  #metric = "ROC"
  
)
#plot(treeTRBX_cv)
#rpart.plot(treeTRBX_cv$finalModel)


#cv = cross validated data
tree_cv <- train(
  AllStar~ BLK + STL + AST + TRB + PTS,
  data = NBA_model,
  method = "rpart",
  trControl = control,
  tuneLength = 8,
  metric = "ROC"
)
#plot(tree_cv)
rpart.plot(tree_cv$finalModel)

#sens vs spec
probs <- predict(tree_cv, testData, type = "prob")[,"Yes"]
preds <- ifelse(probs >= 0.25, "Yes", "No")
preds <- factor(preds, levels=c("No","Yes"))
confusionMatrix(preds, testData$AllStar, positive = "Yes")





# ------------random forests------------




rf_cv <- train(
  AllStar~BLK + STL + AST + TRB + PTS, 
  data = trainData, 
  method="rf",
  tuneLength = 5,
  metric = "ROC",
  trControl = control
  
)
rf_cv
plot(rf_cv)

#sens vs spec
probs <- predict(rf_cv, testData, type = "prob")[,"Yes"]
preds <- ifelse(probs >= 0.25, "Yes", "No") 
preds <- factor(preds, levels=c("No","Yes"))
confusionMatrix(preds, testData$AllStar, positive = "Yes")

rf_importance <- varImp(rf_cv, scale = TRUE)
plot(rf_importance, main = "Random Forest Variable Importance")
