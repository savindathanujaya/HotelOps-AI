import json
import os

import boto3


DEPARTMENT_MAPPING = {
    "Maintenance": "Engineering",
    "Housekeeping": "Housekeeping",
    "IT Support": "IT",
    "Guest Services": "Guest Services",
    "Billing": "Finance",
    "Reservations": "Reservations",
}


class SageMakerTicketClassifier:
    def __init__(self):
        self.endpoint_name = os.getenv(
            "SAGEMAKER_ENDPOINT_NAME",
            "hotelops-ai-demo-inference",
        )
        self.region = os.getenv(
            "AWS_REGION",
            "ap-south-1",
        )

        self.client = boto3.Session().client(
            "sagemaker-runtime",
            region_name=self.region,
        )

    def predict(self, ticket_description: str) -> dict:
        description = ticket_description.strip()

        if not description:
            raise ValueError("Ticket description cannot be empty.")

        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"description": description}),
        )

        prediction = json.loads(
            response["Body"].read().decode("utf-8")
        )

        category = prediction.get("category")
        confidence = prediction.get("confidence")
        requires_review = prediction.get("requires_human_review")

        if category not in DEPARTMENT_MAPPING:
            raise ValueError(
                "The deployed model returned an unknown category."
            )

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            raise ValueError(
                "The deployed model returned an invalid confidence."
            )

        if not isinstance(requires_review, bool):
            raise ValueError(
                "The deployed model returned an invalid review flag."
            )

        return {
            "category": category,
            "department": DEPARTMENT_MAPPING[category],
            "confidence": round(float(confidence), 4),
            "requires_manual_review": requires_review,
            "model_version": "HotelOps-AI-Models/1",
        }


sagemaker_classifier = SageMakerTicketClassifier()
