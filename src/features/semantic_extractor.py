import numpy as np
import torch

from transformers import AutoImageProcessor, AutoModel

from src.preprocessing.image_processor import (
    load_semantic_image
)


class SemanticFeatureExtractor:

    def __init__(
        self,
        model_name="facebook/dinov2-small",
        device="auto",
        image_size=224
    ):

        self.model_name = model_name
        self.image_size = image_size

        if device == "auto":

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        print(f"Loading model: {model_name}")
        print(f"Using device: {self.device}")

        self.processor = (
            AutoImageProcessor.from_pretrained(
                model_name
            )
        )

        self.model = AutoModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)

        self.model.eval()

        # Freeze all model parameters.

        for parameter in self.model.parameters():

            parameter.requires_grad = False

        self.embedding_dim = (
            self.model.config.hidden_size
        )

        print(
            f"Embedding dimension: "
            f"{self.embedding_dim}"
        )

        print("Model loaded successfully")


    @torch.inference_mode()
    def extract_batch(self, image_paths):

        images = [
            load_semantic_image(
                path,
                self.image_size
            )
            for path in image_paths
        ]

        inputs = self.processor(
            images=images,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)

        # Extract the CLS token.

        embeddings = (
            outputs.last_hidden_state[:, 0, :]
        )

        return (
            embeddings
            .float()
            .cpu()
            .numpy()
        )


    def extract_single(self, image_path):

        return self.extract_batch(
            [image_path]
        )[0]


    def model_information(self):

        total_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        return {
            "model_name": self.model_name,
            "device": str(self.device),
            "embedding_dim": self.embedding_dim,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "frozen": trainable_parameters == 0,
            "evaluation_mode": not self.model.training
        }
