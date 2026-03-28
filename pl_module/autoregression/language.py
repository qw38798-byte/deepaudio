from torch import nn
from torch.utils.data import DataLoader, Dataset

from deepaudio.pl_module.utils import NLPBatchProcessor, factory

from .abc import AR


class AutoregressionPLM(AR):
    _is_setup: bool = False
    _embedding: nn.Embedding
    _output_head: nn.Linear

    def setup(self, stage):
        if self._is_setup:
            return

        from datasets import load_dataset
        dataset = load_dataset("Salesforce/wikitext", "wikitext-103-v1")

        # Process the dataset - tokenize the context texts (using a tokenizer from the 🤗 Transformers library)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('bert-base-cased')
        self.tokenizer = tokenizer

        class TrainDataset(Dataset):
            def __len__(self):
                return len(dataset["train"])

            def __getitem__(self, index):
                return tokenizer(dataset["train"][index]['text'])

        self.train_dataset = TrainDataset()
        #
        self._embedding = nn.Embedding(
            num_embeddings=self.tokenizer.vocab_size,
            embedding_dim=self.model.hidden_size,
            padding_idx=self.tokenizer.pad_token_id
        )

        self._output_head = nn.Linear(
            self.model.hidden_size,
            out_features=self.tokenizer.vocab_size,
        )

        self._is_setup = True

    def train_dataloader(self):
        batch_processor: NLPBatchProcessor = self.batch_processor
        return DataLoader(
            self.train_dataset,
            batch_size=16,
            collate_fn=batch_processor.create_collate_fn(
                tokenizer=self.tokenizer,
                fields=["input_ids", "attention_mask"]
            ),
            num_workers=8,
        )

    def default_batch_processor(self):
        return NLPBatchProcessor()

    def parse_batch(self, batch):
        batch_dict = self.batch_processor(batch)
        return batch_dict["input_ids"], batch_dict["attention_mask"]

    @property
    def embedding(self):
        return self._embedding

    @property
    def output_head(self):
        return self._output_head

    @property
    def ignore_index(self):
        return self.tokenizer.pad_token_id

    # def wrap_sample(self, *samples):
    #     return self.batch_processor.create_collate_fn(
    #         tokenizer=self.tokenizer,
    #         fields=["input_ids", "attention_mask"]
    #     )(samples)

    def default_optimizer(self, name):
        if name is None:
            name = factory.OptimizerType.ADAMW

        config = factory.OptimizerConfig(
            name=name,
            lr=1e-5,
            weight_decay=1e-5,
        )
        return factory.Optimizer(config)
# EOF