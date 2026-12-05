from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import joblib
from sklearn.model_selection import cross_val_score
import pandas as pd
from imblearn.over_sampling import ADASYN
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
class pipe:
    def __init__(self,n,ct,model,sampler=None,):
        self.n=n
        self.ct=ct
        self.sampler=sampler
        self.model=model if model is not None else LogisticRegression()
        self.pipeline=self.build()
    def build(self):
        npe=Pipeline(steps=[('Simple',SimpleImputer(strategy='median')),('scale', StandardScaler())])
        cp=Pipeline(steps=[('Simple',SimpleImputer(strategy='most_frequent')),("cate",OneHotEncoder(handle_unknown="ignore"))])
        col=ColumnTransformer([("num",npe,self.n),("cat",cp,self.ct)])
        step=[("column",col)]
        if self.sampler is not None:
            step.append(("smote",self.sampler))
        step.append(('model',self.model))
        
        return Pipeline(steps=step)
    def fit(self,X,Y):
        self.pipeline.fit(X,Y)
        return self
    def cross_val(self,X,Y):
        cv=StratifiedKFold(n_splits=5,shuffle=True, random_state=42)
        return cross_val_score(self.pipeline,X,Y,cv=cv)

    def predict(self,X):
        return self.pipeline.predict(X)
    def save(self,path):
        joblib.dump(self.pipeline, path)
    def score(self,X,Y):
        return self.pipeline.score(X,Y)
d=pd.read_csv('h.csv')

d["Title"] = d["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
d["AgeGroup"] = pd.cut(d["Age"], bins=[0, 12, 18, 60, 100],
                       labels=["Child", "Teen", "Adult", "Senior"]).astype(str)
X = d.drop(["Survived", "Name", "Cabin", "Ticket"], axis=1)
Y=d['Survived']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,random_state=42,test_size=0.2,stratify=Y)

model = pipe(n=["Age", "Fare"], ct=["Title","AgeGroup","Embarked", "Sex", "Pclass"],model=SVC())
smote = pipe(n=["Age", "Fare"], ct=["Title","AgeGroup","Embarked", "Sex", "Pclass"], sampler=ADASYN(random_state=42),model=SVC())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    model.pipeline,
    param_grid={"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
    cv=cv,
    scoring="accuracy",
)
grid.fit(X_train, Y_train)
print("Best:", grid.best_params_)
print("Best CV score:", grid.best_score_)
