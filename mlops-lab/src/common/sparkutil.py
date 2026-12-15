"""Spark session wired to MinIO through the s3a connector."""
import os

from pyspark.sql import SparkSession

HADOOP_AWS = "org.apache.hadoop:hadoop-aws:3.3.4"  # must match the Hadoop version inside pyspark 3.5.x
SPARK_KAFKA = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"


def spark_session(app_name, kafka=False):
    packages = [HADOOP_AWS] + ([SPARK_KAFKA] if kafka else [])
    return (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.jars.packages", ",".join(packages))
        .config("spark.hadoop.fs.s3a.endpoint", os.environ.get("S3_ENDPOINT", "http://minio:9000"))
        .config("spark.hadoop.fs.s3a.access.key", os.environ.get("S3_ACCESS_KEY", "minioadmin"))
        .config("spark.hadoop.fs.s3a.secret.key", os.environ.get("S3_SECRET_KEY", "minioadmin"))
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        # lets Arrow (used by mapInPandas) allocate memory on Java 17+
        .config("spark.driver.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
        .config("spark.executor.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
        # image work is heavy per row: send small Arrow batches to the Python workers
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "8")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
        .getOrCreate()
    )


def lake(bucket, path):
    """Spark path for a MinIO location, e.g. lake('datasets', 'pairs/v1/pairs')."""
    return f"{os.environ.get('LAKE_SCHEME', 's3a://')}{bucket}/{path}"