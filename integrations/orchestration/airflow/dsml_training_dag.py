"""Apache Airflow DAG: train, document, govern and register a DSML model.

Every step runs the `dsml` / `dsml-serve` CLIs from the DSML container image, so workers
need nothing but a container runtime (KubernetesPodOperator or DockerOperator). Promotion to
production is left to a human approver (`dsml-serve registry approve`): the DAG stops at
staging by design.

Requires: apache-airflow-providers-cncf-kubernetes. Set the Airflow Variables
`dsml_image` and `dsml_registry_pvc`.
"""
from datetime import datetime

from airflow import DAG
from airflow.models import Variable
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from kubernetes.client import models as k8s

IMAGE = Variable.get("dsml_image", default_var="ghcr.io/dataspoof/dsml-serve:0.1.0")
PVC = Variable.get("dsml_registry_pvc", default_var="dsml-registry")
MODEL = "churn"

volume = k8s.V1Volume(name="work", persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(claim_name=PVC))
mount = k8s.V1VolumeMount(name="work", mount_path="/work")
security = k8s.V1SecurityContext(run_as_non_root=True, read_only_root_filesystem=True, allow_privilege_escalation=False,
                                 capabilities=k8s.V1Capabilities(drop=["ALL"]))


def step(task_id, binary, *args):
    return KubernetesPodOperator(
        task_id=task_id,
        name=f"dsml-{task_id}",
        image=IMAGE,
        cmds=[f"/usr/local/bin/{binary}"],
        arguments=list(args),
        volumes=[volume],
        volume_mounts=[mount],
        container_security_context=security,
        get_logs=True,
    )


with DAG(
    dag_id="dsml_train_and_register",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    tags=["dsml", "ml"],
) as dag:
    ds = "{{ ds_nodash }}"
    data_card = step("data_card", "dsml", "data-card", "--data", "/work/data/train.csv", "--target", "churned",
                     "--out", f"/work/runs/{ds}/data_card.md")
    train = step("train", "dsml", "fit-stream", "--model", "SGDClassifier", "--train", "/work/data/train.parquet",
                 "--target", "churned", "--epochs", "5", "--out", f"/work/runs/{ds}/model.dsmf")
    card = step("model_card", "dsml", "model-card", "--artifact", f"/work/runs/{ds}/model.dsmf",
                "--data", "/work/data/holdout.csv", "--target", "churned", "--sensitive", "region",
                "--out", f"/work/runs/{ds}/model_card.md")
    manifest = step("manifest", "dsml", "manifest", "--artifact", f"/work/runs/{ds}/model.dsmf",
                    "--train", "/work/data/train.csv", "--target", "churned", "--out", f"/work/runs/{ds}/manifest.json")
    register = step("register", "dsml-serve", "registry", "register", "--root", "/work/registry", "--name", MODEL,
                    "--artifact", f"/work/runs/{ds}/model.dsmf", "--reference", "/work/data/reference.csv",
                    "--by", "airflow", "--description", f"weekly retrain {ds}")

    data_card >> train >> [card, manifest] >> register
