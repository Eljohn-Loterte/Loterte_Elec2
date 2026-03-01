from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, desc, round

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("LAB2") \
    .getOrCreate()

# Load the Data Set
file_path = "Smartphone_Usage_Productivity_Dataset_50000.csv"
df = spark.read.csv(file_path, header=True, inferSchema=True)

# =============================================
# Partition Strat #1: Hash Partition by Column
# =============================================
df_hash_partitioned = df.repartition("Occupation")

# Transformation Pipeline 1: Filter, Group, Aggregate, and Sort
print("--- Pipeline 1: Smartphone Usage Stats for Students ---")
pipeline_1 = (df_hash_partitioned
    .filter(col("Occupation") == "Student")
    .groupBy("Device_Type")
    .agg(
        round(avg("Daily_Phone_Hours"), 2).alias("Avg_Daily_Phone_Hours"),
        round(avg("Social_Media_Hours"), 2).alias("Avg_Social_Media_Hours"),
        count("User_ID").alias("Total_Students")
    )
    .orderBy(desc("Total_Students"))
)

pipeline_1.show()

# =========================================================
# Partition Strat #2: Range Partition by a Numerical Column
# =========================================================
df_range_partitioned = df.repartitionByRange(4, "Age")

# Transformation Pipeline 2: Feature Engineering, Grouping, and Sorting
print("--- Pipeline 2: Productivity & Stress for Students (Ages 18-25) ---")
pipeline_2 = (df_range_partitioned
    # Filter for ages 18 to 25 AND only grab Students
    .filter((col("Age") >= 18) & (col("Age") <= 25))
    .filter(col("Occupation") == "Student")
    # Group by Age to see trends
    .groupBy("Age")
    .agg(
        round(avg("Work_Productivity_Score"), 2).alias("Avg_Productivity"),
        round(avg("Stress_Level"), 2).alias("Avg_Stress"),
        round(avg("Sleep_Hours"), 2).alias("Avg_Sleep")
    )
    # Sort the final output by Age ascending
    .orderBy("Age")
)

pipeline_2.show() # Adjust to find an age range: example ages 18 - 25

# Stop the Spark session
spark.stop()