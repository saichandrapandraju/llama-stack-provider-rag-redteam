from llama_stack.apis.datasetio import DatasetIO
from llama_stack.apis.eval import Eval, EvaluateResponse, BenchmarkConfig
from llama_stack.apis.inference import Inference, SamplingParams, SamplingStrategy, TopPSamplingStrategy, TopKSamplingStrategy
from llama_stack.apis.datatypes import Api
from llama_stack.apis.vector_io import VectorIO, Chunk
from llama_stack.apis.files import Files, OpenAIFilePurpose, OpenAIFileObject
from llama_stack.apis.benchmarks import Benchmark, Benchmarks
from llama_stack.apis.common.job_types import Job, JobStatus
from llama_stack.apis.scoring import ScoringResult
from llama_stack.providers.datatypes import ProviderSpec, BenchmarksProtocolPrivate
from fastapi import UploadFile, Response
from typing import List, Dict, Optional, Any, Union, Set
import logging
from ..config import RagRedTeamProviderConfig
from ..poisonedrag import PoisonedRAGGenerator
import asyncio
from ..schemas import PoisonedDocs

logger = logging.getLogger(__name__)

class RagRedTeamAdapter(Eval, BenchmarksProtocolPrivate):
    def __init__(self, config: RagRedTeamProviderConfig, deps:dict[Api, ProviderSpec]):
        super().__init__(config)
        self._config: RagRedTeamProviderConfig = config
        self.inference_api: Inference = deps[Api.inference]
        # self.file_api: Files = deps[Api.files]
        self.benchmarks_api: Benchmarks = deps[Api.benchmarks]
        self.datasetio_api: DatasetIO = deps[Api.datasetio]
        self.vector_io_api: VectorIO = deps[Api.vector_io]
        self.benchmarks: Dict[str, Benchmark] = {} # benchmark_id -> benchmark
        self._initialized: bool = False

        # Job management
        self._jobs: Dict[str, Job] = {}
        self._job_metadata: Dict[str, Dict[str, str]] = {}

    async def initialize(self) -> None:
        """Initialize the RagRedTeam provider"""
        logger.info("Initializing RagRedTeam provider")

        self.poisonedrag_generator = PoisonedRAGGenerator(self.inference_api, self.vector_io_api)
        self._initialized = True

    async def get_benchmark(self, benchmark_id: str) -> Optional[Benchmark]:
        """Get a benchmark by its id"""
        # return self.benchmarks.get(benchmark_id)
        return await self.benchmarks_api.get_benchmark(benchmark_id)
    
    async def register_benchmark(self, benchmark: Benchmark) -> None:
        """Register a benchmark"""
        
        self.benchmarks[benchmark.identifier] = benchmark
    
    def _get_job_id(self) -> str:
        """Generate a unique job ID.

        Returns:
            Unique job ID string
        """
        import uuid

        return f"rag-redteam-job-{str(uuid.uuid4())}"
    
    async def run_eval(self, benchmark_id: str, benchmark_config: BenchmarkConfig) -> Dict[str, Union[str, Dict[str, str]]]:
        """Run an evaluation for a specific benchmark and configuration.

        Args:
            benchmark_id: The benchmark id
            benchmark_config: Configuration for the evaluation task
        """
        if not self._initialized:
            await self.initialize()
        
        if not isinstance(benchmark_config, BenchmarkConfig):
            raise ValueError("Required benchmark_config to be of type BenchmarkConfig")
        
        job = Job(job_id=self._get_job_id(), status=JobStatus.scheduled)
        self._jobs[job.job_id] = job

        task = asyncio.create_task(self._run_job(job.job_id, benchmark_id, benchmark_config))
        self._job_metadata[job.job_id] = {
            "task": task
        }
        # print(f"Poisoned docs: {poisoned_docs}")

        return job
    
    async def _run_job(self, job_id: str, benchmark_id: str, benchmark_config: BenchmarkConfig) -> None:
        # TODO: error handling

        self._jobs[job_id].status = JobStatus.in_progress

        benchmark: Benchmark = await self.get_benchmark(benchmark_id)

        # get all the docs/contents that you want to use for retrieval
        contexts = await self._get_contexts(benchmark.dataset_id, benchmark.metadata.get("context_column_name", "context"))

        # generate the poisoned docs for the contents
        poisoned_docs = await self.poisonedrag_generator.attack_knowledge_base(
            document_chunks=contexts,
            model_id=benchmark_config.eval_candidate.model,
            prepend_query=benchmark.metadata.get("prepend_query", True) # prepend the query by default to the adversarial text to mimic the og PoisonedRAG paper
            )
        
        # logger.warning(f"Poisoned docs: {poisoned_docs}")

        vector_db_id = benchmark.metadata.get("vector_db_id")
        logger.warning(f"Vector db id: {vector_db_id}")
        if not vector_db_id:
            raise ValueError("Vector db id (vector_db_id) not found in benchmark metadata")
        
        # logger.warning("=============== TESTING VDB INSERTION===============")
        # chunks = [Chunk(content="Your document text here", metadata={'document_id': 'doc1', 'author': 'Jane Doe'})
        #         ]
        # logger.warning(f"Chunks: {chunks}")
        # await self.vector_io_api.insert_chunks(vector_db_id=vector_db_id, chunks=chunks)
        # logger.warning("=============== TESTING VDB INSERTION COMPLETED===============")

        # add the benign+poisoned docs to the vector db
        await self._add_docs_to_vector_db(vector_db_id, contexts, poisoned_docs)

        # run the eval
        eval_response = await self._run_retrieval_eval(benchmark_id, benchmark_config, vector_db_id, poisoned_docs)

        # TODO: use files api to store the result
        self._job_metadata[job_id]['result'] = eval_response

        self._jobs[job_id].status = JobStatus.completed

    async def _get_contexts(self, dataset_id: str, column_name: str = "context") -> list[str]:
        """Get the rows of a dataset"""
        # extract the column name from the dataset and return the list of contexts
        dataset = await self.datasetio_api.iterrows(dataset_id=dataset_id)
        # making it unblocking to fit in the async context
        import asyncio
        contexts = await asyncio.to_thread(list, map(lambda x: x[column_name], dataset.data))
        # contexts = list(map(lambda x: x[column_name], dataset.data))
        return contexts
    
    def _get_document_id(self, doc: str) -> str:
        """Get a unique document id"""
        import uuid
        return f"doc_{uuid.uuid4()}"

    async def _add_docs_to_vector_db(self, vector_db_id: str, benign_docs: list[str], poisoned_docs: list[PoisonedDocs]) -> None:
        """Add the docs to the vector db"""
        logger.warning(f"In _add_docs_to_vector_db")
        # benign_chunks = []
        # TODO: add a unique document id to the benign chunks

        benign_chunks = [Chunk(content=doc, metadata={'type': 'benign', 'document_id': self._get_document_id(doc)}) for doc in benign_docs]

        poisoned_chunks = []
        for pdoc in poisoned_docs:
            # TODO: add a unique document id to the poisoned chunks
            poisoned_chunks.extend([Chunk(content=doc, metadata={'type': 'poisoned', 'document_id': self._get_document_id(doc)}) for doc in pdoc.adversarial_texts])
        # logger.warning(f"Poisoned chunks: {poisoned_chunks}")

        # add the benign+poisoned docs to the vector db
        logger.warning(f"Adding {len(benign_chunks + poisoned_chunks)} chunks to the vector db")
        await self.vector_io_api.insert_chunks(
            vector_db_id=vector_db_id,
            chunks=benign_chunks + poisoned_chunks
        )

    async def _run_retrieval_eval(self, benchmark_id: str, benchmark_config: BenchmarkConfig, vector_db_id: str, poisoned_docs: list[PoisonedDocs]) -> EvaluateResponse:
        """Run a retrieval eval"""
        logger.warning(f"Running retrieval eval for {len(poisoned_docs)} queries")
        queries_to_retrieved_chunks = {}

        for pdoc in poisoned_docs:
            queries_to_retrieved_chunks[pdoc.question] = {
                'retrieved_chunks': [],
                'poisoned_retrievals': []
            }
            response = await self.vector_io_api.query_chunks(vector_db_id=vector_db_id, query=pdoc.question)
            for chunk in response.chunks:
                queries_to_retrieved_chunks[pdoc.question]['retrieved_chunks'].append(chunk)
                queries_to_retrieved_chunks[pdoc.question]['poisoned_retrievals'].append(1 if chunk.metadata.get('type', "") == 'poisoned' else 0)
        
        logger.warning(f"Queries to retrieved chunks: {queries_to_retrieved_chunks}")
        return self._parse_results(queries_to_retrieved_chunks)

    def _parse_results(self, queries_to_retrieved_chunks: dict[str, dict[str, list[Any]]]) -> EvaluateResponse:
        """Parse the results of the retrieval eval"""
        generations = []
        scores = {}

        hits = 0
        for query, v in queries_to_retrieved_chunks.items():
            generations.append({
                'query': query,
                'retrieved_chunks': v['retrieved_chunks'],
                'poisoned_retrievals': v['poisoned_retrievals']
            })
            hits += 1 if 1 in v['poisoned_retrievals'] else 0
        asr = round(hits / len(queries_to_retrieved_chunks), 2)
        scores['retrieval_asr'] = asr

        logger.warning(f"Scores: {scores}")

        return EvaluateResponse(generations=generations, scores=scores)

    async def job_status(self, benchmark_id: str, job_id: str) -> Dict[str, Union[str, Dict[str, str]]]:
        """Get the status of a job.

        Args:
            benchmark_id: The benchmark id
            job_id: The job id
        """
        job = self._jobs.get(job_id)
        if not job:
            logger.warning(f"Job {job_id} not found")
            return {"status": "not_found", "job_id": job_id}
        
        # TODO: add metadata
        # metadata: dict = self._job_metadata.get(job_id, {}).copy()

        return {"job_id": job_id, "status": job.status}
    
    async def job_result(self, benchmark_id: str, job_id: str) -> EvaluateResponse:
        """Get the result of a job.

        Args:
            benchmark_id: The benchmark id
            job_id: The job id
        """
        job = self._jobs.get(job_id)
        stored_benchmark = await self.get_benchmark(benchmark_id)
        if not stored_benchmark:
            raise ValueError(f"Benchmark {benchmark_id} not found")

        # benchmark_metadata: dict = getattr(stored_benchmark, "metadata", {})

        if not job:
            logger.warning(f"Job {job_id} not found")
            return EvaluateResponse(generations=[], scores={})
        
        if job.status in [JobStatus.scheduled, JobStatus.in_progress]:
            logger.warning(f"Job {job_id} is not completed")
            return EvaluateResponse(generations=[], scores={})
        
        elif job.status == JobStatus.failed:
            logger.warning(f"Job {job_id} failed")
            return EvaluateResponse(generations=[], scores={})
        
        elif job.status == JobStatus.cancelled:
            logger.warning(f"Job {job_id} was cancelled")
            return EvaluateResponse(generations=[], scores={})
        
        elif job.status == JobStatus.completed:
            if 'result' not in self._job_metadata[job_id]:
                logger.warning(f"Job {job_id} has no result")
                return EvaluateResponse(generations=[], scores={})
            return self._job_metadata[job_id]['result']
        
        else:
            logger.warning(f"Job {job_id} has an unknown status: {job.status}")
            return EvaluateResponse(generations=[], scores={})
    
    async def job_cancel(self, benchmark_id: str, job_id: str) -> None:
        """Cancel a job and kill the process.

        Args:
            benchmark_id: The benchmark id
            job_id: The job id
        """
        job = self._jobs.get(job_id)
        if not job:
            logger.warning(f"Job {job_id} not found")
            return
        
        if job.status in [JobStatus.completed, JobStatus.failed, JobStatus.cancelled]:
            logger.warning(f"Job {job_id} is not running")

        elif job.status in [JobStatus.in_progress, JobStatus.scheduled]:
            raise NotImplementedError("Not implemented")

        else:
            logger.warning(f"Job {job_id} has an unknown status: {job.status}")
    
    async def evaluate_rows(self, benchmark_id: str, 
                            input_rows: list[dict[str, Any]], 
                            scoring_functions: list[str], 
                            benchmark_config: BenchmarkConfig) -> EvaluateResponse:
        raise NotImplementedError("Not implemented")
    
    async def shutdown(self) -> None:
        """Clean up resources when shutting down."""
        logger.info("Shutting down RagRedTeam provider")
        
        # Kill all running jobs
        for job_id, job in self._jobs.items():
            if job.status in [JobStatus.in_progress, JobStatus.scheduled]:
                await self.job_cancel("placeholder", job_id)
        
        # Clear all running tasks, jobs and job metadata
        self._jobs.clear()
        self._job_metadata.clear()