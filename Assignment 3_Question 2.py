import pandas as pd
import matplotlib.pyplot as plt

crime_file = open(file= 'C:/Users/trant/PyCharmMiscProject/Data 221/Data 221_Assignment 3/crime1.csv', mode='r')

CrimeData = pd.read_csv(crime_file)

focus_column = CrimeData["ViolentCrimesPerPop"]

x_values = list(focus_column)

# create a histogram
plt.hist(x_values, bins = 8, edgecolor = "black")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Number of Communities")
plt.title("Distribution of Violent Crimes Per Population")
plt.show()

# create a boxplot
plt.boxplot(focus_column)
plt.xlabel("Value") # switch the name between x and y-axis since the boxplot is vertical
plt.ylabel("Violent Crimes Per Population")
plt.title("Box Plot of Violent Crimes Per Population")
plt.show()

crime_file.close()

# --- ANSWERS ---
# The histogram shows that most communities in the column ViolentCrimesPerPop are concentrated in the lower or slightly middle range, mostly between 0.1 and 0.5 values.
# As the value increases along the x-axis to the right, the frequency gradually decreases, indicating that there's only a few communities that have very high crime rates.
# This creates a right-skewed distribution, with a longer tail at the higher end of the values, as shown in the histogram.
# For the boxplot, it shows the median as a colored line in the box at somewhere around 0.4, or a little bit less than 0.4, which it represents the middle value of the data (or the 50th percentile).
# Additionally, the median in the boxplot also indicates the skewness of data based on its position within the box.
# For which we can assume where all values are leaning towards, just like the histogram.
# Finally, based on the boxplot, it doesn't show any clear outliers since there are no points beyond the whiskers.
# Although, the upper whisker is longer, the values are still within the normal range of the data.
