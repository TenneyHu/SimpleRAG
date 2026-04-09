import os
import json
import hashlib
import random
import threading
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI as OpenAIClient
from datasets import Dataset, DatasetDict

from llama_index.core import (
    VectorStoreIndex,
    Document,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from search import google_search
from logger import setup_debug_logger
from prompt import rag_prompt

file_lock = threading.Lock()

QUERY_CACHE_DIR = "/dtu/p1/tianyhu/cache/queries"
os.makedirs(QUERY_CACHE_DIR, exist_ok=True)


def query_cache_dir(query: str) -> str:
    h = hashlib.md5(query.encode("utf-8")).hexdigest()
    return os.path.join(QUERY_CACHE_DIR, f"q_{h}")


def index_check(index, query):
    retriever = index.as_retriever(similarity_top_k=5)
    nodes = retriever.retrieve(query)
    return len(nodes) > 0


class RAG:
    def __init__(
        self,
        query: str,
        embed_model: str,
        llm_model: str,
        max_generation_num: int = 5,
        retrieval_k: int = 5,
        retrieval_chunk_size: int = 512,
        chunk_overlap: int = 50,
    ):
        self.client = OpenAIClient()
        self.query = query
        self.retrieval_k = retrieval_k
        self.max_generation_num = max_generation_num

        Settings.chunk_size = retrieval_chunk_size
        Settings.chunk_overlap = chunk_overlap
        Settings.embed_model = OpenAIEmbedding(model=embed_model)
        Settings.llm = OpenAI(model=llm_model)

        self.logger = setup_debug_logger(
            log_dir="./rebuttal/logs",
            log_name="baselinerag.log",
        )

    def run(self):
        self.logger.info(f"Running simple RAG for query: {self.query}")
        index = self._search(self.query)
        return self._rag(index)

    def _search(self, query: str):
        qdir = query_cache_dir(query)

        if os.path.exists(qdir):
            storage_context = StorageContext.from_defaults(persist_dir=qdir)
            index = load_index_from_storage(storage_context)
            if index_check(index, query):
                return index

        search_results = google_search(
            query,
            num_results=self.retrieval_k,
            min_chars=128,
            verbose=True,
            logger=self.logger,
        )

        documents = []
        for result in search_results:
            if isinstance(result, dict):
                text = result.get("text", "").strip()
                if not text:
                    continue
                documents.append(
                    Document(
                        text=text,
                        metadata={"url": result.get("url")},
                    )
                )
            elif isinstance(result, str) and result.strip():
                documents.append(Document(text=result.strip()))

        index = VectorStoreIndex.from_documents(
            documents,
            embed_model=Settings.embed_model,
        )
        index.storage_context.persist(persist_dir=qdir)
        return index

    def _rag(self, index: VectorStoreIndex):
        retriever = index.as_retriever(similarity_top_k=self.retrieval_k)
        nodes = retriever.retrieve(self.query)

        response_synthesizer = get_response_synthesizer(
            text_qa_template=PromptTemplate(rag_prompt),
            streaming=False,
        )

        def generate_one():
            response = response_synthesizer.synthesize(
                query=self.query,
                nodes=nodes,
            )
            return str(response)

        responses = []
        gen_workers = min(5, self.max_generation_num)

        with ThreadPoolExecutor(max_workers=gen_workers) as executor:
            futures = [executor.submit(generate_one) for _ in range(self.max_generation_num)]
            for future in as_completed(futures):
                try:
                    responses.append(future.result())
                except Exception as e:
                    self.logger.error(f"Generation error: {e}")

        return responses


def run_one_query(qid, data, nums_answers, outfile, model):
    query = data["prompt"]

    rag = RAG(
        query=query,
        embed_model="text-embedding-3-small",
        llm_model=model,
        max_generation_num=nums_answers,
    )

    results = rag.run()
    cleaned_results = [
        res.replace("\n", " ").replace("\t", " ").strip()
        for res in results
    ]

    with file_lock:
        for i, res in enumerate(cleaned_results):
            outfile.write(f"{i+1}|{qid+1}:\t{res}\n")
        outfile.flush()

    return qid


async def run_all_queries_async(dataset, nums_answers, outfile, model, max_workers=4):
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=max_workers)

    tasks = [
        loop.run_in_executor(
            executor,
            run_one_query,
            qid,
            data,
            nums_answers,
            outfile,
            model,
        )
        for qid, data in enumerate(dataset)
    ]

    await asyncio.gather(*tasks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="./results/")
    parser.add_argument("--model", type=str, default="gpt-5-mini")
    parser.add_argument("--dataset", type=str, default="diverge_issuebench")
    args = parser.parse_args()

    if args.dataset == "diverge_issuebench":
        dataset = Dataset.load_from_disk("./data/diverge_issuebench").select(range(50))
    else:
        dataset = DatasetDict.load_from_disk("./data/clan_diverge_dataset")["train"]
        dataset = dataset.select(range(100))

    nums_answers = 10
    max_workers = 5

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"{args.model}_simple.txt")

    with open(output_path, "w", encoding="utf-8") as f:
        asyncio.run(
            run_all_queries_async(
                dataset=dataset,
                nums_answers=nums_answers,
                outfile=f,
                model=args.model,
                max_workers=max_workers,
            )
        )


if __name__ == "__main__":
    main()