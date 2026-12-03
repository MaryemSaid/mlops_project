
from pipeline_prefect import all_flow

if __name__ == "__main__":
    all_flow.serve(
        name="ml-pipeline-all",
        cron="0 2 * * *"
    )
