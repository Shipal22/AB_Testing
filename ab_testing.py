import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

#EDIT COLUMNS NAME AND CSV ADDRESS BEFORE USE, ACCORDING TO TOUR CSV
df = pd.read_csv('/content/ab_testing.csv')

df.head()
df.tail()

Total_count_yes = df.groupby('Group')['Conversion'].apply(lambda x: x=='Yes').sum()
A_total = ((df['Group'] == 'A')).sum()
B_total = ((df['Group'] == 'B')).sum()
A_count_yes = ((df['Conversion'] == 'Yes') & (df['Group'] == 'A')).sum()
B_count_yes = ((df['Conversion'] == 'Yes') & (df['Group'] == 'B')).sum()
A_percent = A_count_yes/A_total
B_percent = B_count_yes/B_total
T_percent = (A_count_yes+B_count_yes)/(A_total+B_total)
pooled_hat = (A_count_yes + B_count_yes) / (A_total + B_total)
pooled_hat_varience = ((pooled_hat * (1 - pooled_hat)) * (1/A_total + 1/B_total))
SE = np.sqrt(pooled_hat_varience)
test_stat = (A_percent - B_percent)/SE
alpha = 0.05
delta = 0.1
z_critic = norm.ppf(1-alpha/2)
p_value = 2*norm.sf(abs(test_stat))
confidence_interval =[
    round((A_percent - B_percent) - z_critic * SE,3),
    round((A_percent - B_percent) + z_critic * SE,3)
]
print("Total_count_yes :",Total_count_yes)
print("A_count_yes :",A_count_yes)
print("B_count_yes :",B_count_yes)
print("A_total :",A_total)
print("B_total :",B_total)
print("Conversion probability in A :",A_percent)
print("Conversion probability in B :",B_percent)
print("Conversion probability in total :",T_percent)
print("pooled_hat is:",pooled_hat)
print("pooled_varience is :",pooled_hat_varience)
print("Standard varience is : ", SE)
print("Test statistics (Z) for 2 sample Z test is : ",test_stat)
print("Significance level(alpha) is : ",alpha)
print("Z critical is :" ,z_critic)
print("P value is : ",p_value)

def statistical_significance(p_value,alpha) :
  print(f"P_value for our test stats is {p_value}")
  print(f"Significance level is {alpha}")
  if(p_value < alpha):
    print(f"Since p-value < α ({alpha}), we have enough evidence to reject the null hypothesis.")
  else:
    print(f"Since p-value > α ({alpha}), we don't have enough evidence to reject the null hypothesis.")

def is_practical_significance(confidance_interval,delta):
  if (delta <= confidence_interval[0]):
    print(f"We have practical significance! \nWith MDE of {delta}, The difference between A and B groups is practical significant.")
  else:
    print(f"We don't have practical significance! \nWith MDE of {delta}, The difference between A and B groups is not practical significant.")



statistical_significance(p_value,alpha)
print(f"confidence_interval is [{confidence_interval[0]},{confidence_interval[1]}]")
is_practical_significance(confidence_interval,delta)

