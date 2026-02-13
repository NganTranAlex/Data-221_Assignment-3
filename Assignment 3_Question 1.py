import pandas as pd

crime_file = open(file= 'C:/Users/trant/PyCharmMiscProject/Data 221/Data 221_Assignment 3/crime1.csv', mode='r')

CrimeData = pd.read_csv(crime_file)

focus_column = CrimeData["ViolentCrimesPerPop"]

# calculate statistical measures
mean = focus_column.mean()
median = focus_column.median()
standard_deviation = focus_column.std()
minimum_val = focus_column.min()
maximum_val = focus_column.max()

print(mean) # round to 2 decimal places = 0.44
print(median) # 0.39
print(standard_deviation) # round to 2 decimal places = 0.28
print(minimum_val) # 0.02
print(maximum_val) # 1.0

crime_file.close()

# --- ANSWERS ---
# 1. Compare the mean and median
# After calculating using .mean() and .median() for the "ViolentCrimesPerPop" column,
# We can see that the mean = 0.44 and the median = 0.39, for which the mean is greater than the median
# Hence, the graph (or the distribution of the graph) will be skewed to the right (right-skewed or positively skewed)

# 2. If there are extreme values (very large or very small)
# The mean is significantly more affected by the extreme values (outliers) than the median
# Because the mean is the sum of all values divided by the count, an extremely high or low value can pull in towards that direction, making the data more inaccurate
# The mean uses all the data points in its calculations
# Meanwhile, the median is based on its ordered position. Therefore, it remains stable even if there are extreme values


