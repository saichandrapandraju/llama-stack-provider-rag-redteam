from llama_stack.schema_utils import json_schema_type
from typing import Dict, Any, Union
from pydantic import BaseModel, Field, field_validator
from pathlib import Path

@json_schema_type
class RagRedTeamProviderConfig(BaseModel):
    base_url: str = Field(
        default="http://localhost:8080/v1",
        description="The base URL for the OpenAI API compatible remote model serving endpoint",
    )
    tls_verify: Union[bool, str] = Field(
        default=True,
        description="Whether to verify TLS certificates. Can be a boolean or a path to a CA certificate file.",
    )

    @field_validator("tls_verify")
    @classmethod
    def validate_tls_verify(cls, v):
        if isinstance(v, str):
            # Otherwise, treat it as a cert path
            cert_path = Path(v).expanduser().resolve()
            if not cert_path.exists():
                raise ValueError(f"TLS certificate file does not exist: {v}")
            if not cert_path.is_file():
                raise ValueError(f"TLS certificate path is not a file: {v}")
            return v
        return v


    @field_validator("base_url", mode="before")
    @classmethod
    def validate_base_url_garak_model_type(cls, v):
        if isinstance(v, str):
            return v.strip()
        raise ValueError("base_url must be string")
    
    @classmethod
    def sample_run_config(
        cls,
        base_url: str = "${env.BASE_URL}",
        tls_verify: Union[bool, str] = "${env.RAG_RED_TEAM_TLS_VERIFY:=true}",
        **kwargs,
    ) -> Dict[str, Any]:

        return {
            "base_url": base_url,
            "tls_verify": tls_verify,
            **kwargs,
        }

__all__ = ["RagRedTeamProviderConfig"]