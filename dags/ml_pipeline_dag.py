from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator
from datetime import datetime

default_args = {
    "owner": "taha",
    "start_date": datetime(2025, 1, 1),
    "retries": 1,
}

with DAG(
    dag_id="ml_pipeline_fast",
    default_args=default_args,
    schedule_interval=None,
    catchup=False,
    description="Fast end-to-end ML pipeline with Airflow"
) as dag:

    init_db = BashOperator(
        task_id="init_db",
        bash_command="python src/init_db.py"
    )

    run_pipeline = BashOperator(
        task_id="run_pipeline",
        bash_command="python src/pipeline.py"
    )

    init_db >> run_pipeline