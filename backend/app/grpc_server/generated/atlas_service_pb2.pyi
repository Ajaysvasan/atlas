from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class QueryStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    QUERY_STATUS_UNSPECIFIED: _ClassVar[QueryStatus]
    QUERY_STATUS_COMPLETED: _ClassVar[QueryStatus]
    QUERY_STATUS_COMPLETED_WITH_WARNINGS: _ClassVar[QueryStatus]

class IngestStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    INGEST_STATUS_UNSPECIFIED: _ClassVar[IngestStatus]
    INGEST_STATUS_COMPLETED: _ClassVar[IngestStatus]
    INGEST_STATUS_PARTIAL: _ClassVar[IngestStatus]
    INGEST_STATUS_FAILED: _ClassVar[IngestStatus]

class FileStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FILE_STATUS_UNSPECIFIED: _ClassVar[FileStatus]
    FILE_STATUS_INGESTED: _ClassVar[FileStatus]
    FILE_STATUS_REJECTED: _ClassVar[FileStatus]
    FILE_STATUS_FAILED: _ClassVar[FileStatus]
    FILE_STATUS_NOT_INGESTED: _ClassVar[FileStatus]
QUERY_STATUS_UNSPECIFIED: QueryStatus
QUERY_STATUS_COMPLETED: QueryStatus
QUERY_STATUS_COMPLETED_WITH_WARNINGS: QueryStatus
INGEST_STATUS_UNSPECIFIED: IngestStatus
INGEST_STATUS_COMPLETED: IngestStatus
INGEST_STATUS_PARTIAL: IngestStatus
INGEST_STATUS_FAILED: IngestStatus
FILE_STATUS_UNSPECIFIED: FileStatus
FILE_STATUS_INGESTED: FileStatus
FILE_STATUS_REJECTED: FileStatus
FILE_STATUS_FAILED: FileStatus
FILE_STATUS_NOT_INGESTED: FileStatus

class QueryRequest(_message.Message):
    __slots__ = ("request_id", "user_id", "conversation_id", "query", "metadata")
    class MetadataEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    user_id: str
    conversation_id: str
    query: str
    metadata: _containers.ScalarMap[str, str]
    def __init__(self, request_id: _Optional[str] = ..., user_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., query: _Optional[str] = ..., metadata: _Optional[_Mapping[str, str]] = ...) -> None: ...

class QueryResponse(_message.Message):
    __slots__ = ("request_id", "conversation_id", "conversation_name", "new_conversation", "answer", "status", "execution_time_ms", "retry_count", "warnings", "persisted", "stage_ms", "mode", "thinking_path")
    class StageMsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: int
        def __init__(self, key: _Optional[str] = ..., value: _Optional[int] = ...) -> None: ...
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_NAME_FIELD_NUMBER: _ClassVar[int]
    NEW_CONVERSATION_FIELD_NUMBER: _ClassVar[int]
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    RETRY_COUNT_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    PERSISTED_FIELD_NUMBER: _ClassVar[int]
    STAGE_MS_FIELD_NUMBER: _ClassVar[int]
    MODE_FIELD_NUMBER: _ClassVar[int]
    THINKING_PATH_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    conversation_id: str
    conversation_name: str
    new_conversation: bool
    answer: str
    status: QueryStatus
    execution_time_ms: int
    retry_count: int
    warnings: _containers.RepeatedScalarFieldContainer[str]
    persisted: bool
    stage_ms: _containers.ScalarMap[str, int]
    mode: str
    thinking_path: str
    def __init__(self, request_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., conversation_name: _Optional[str] = ..., new_conversation: _Optional[bool] = ..., answer: _Optional[str] = ..., status: _Optional[_Union[QueryStatus, str]] = ..., execution_time_ms: _Optional[int] = ..., retry_count: _Optional[int] = ..., warnings: _Optional[_Iterable[str]] = ..., persisted: _Optional[bool] = ..., stage_ms: _Optional[_Mapping[str, int]] = ..., mode: _Optional[str] = ..., thinking_path: _Optional[str] = ...) -> None: ...

class IngestRequest(_message.Message):
    __slots__ = ("header", "file_start", "chunk", "file_end")
    HEADER_FIELD_NUMBER: _ClassVar[int]
    FILE_START_FIELD_NUMBER: _ClassVar[int]
    CHUNK_FIELD_NUMBER: _ClassVar[int]
    FILE_END_FIELD_NUMBER: _ClassVar[int]
    header: IngestHeader
    file_start: FileStart
    chunk: FileChunk
    file_end: FileEnd
    def __init__(self, header: _Optional[_Union[IngestHeader, _Mapping]] = ..., file_start: _Optional[_Union[FileStart, _Mapping]] = ..., chunk: _Optional[_Union[FileChunk, _Mapping]] = ..., file_end: _Optional[_Union[FileEnd, _Mapping]] = ...) -> None: ...

class IngestHeader(_message.Message):
    __slots__ = ("request_id", "user_id", "file_count")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    FILE_COUNT_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    user_id: str
    file_count: int
    def __init__(self, request_id: _Optional[str] = ..., user_id: _Optional[str] = ..., file_count: _Optional[int] = ...) -> None: ...

class FileStart(_message.Message):
    __slots__ = ("file_index", "filename", "content_type", "size_bytes")
    FILE_INDEX_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    CONTENT_TYPE_FIELD_NUMBER: _ClassVar[int]
    SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    file_index: int
    filename: str
    content_type: str
    size_bytes: int
    def __init__(self, file_index: _Optional[int] = ..., filename: _Optional[str] = ..., content_type: _Optional[str] = ..., size_bytes: _Optional[int] = ...) -> None: ...

class FileChunk(_message.Message):
    __slots__ = ("file_index", "data")
    FILE_INDEX_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    file_index: int
    data: bytes
    def __init__(self, file_index: _Optional[int] = ..., data: _Optional[bytes] = ...) -> None: ...

class FileEnd(_message.Message):
    __slots__ = ("file_index", "sha256")
    FILE_INDEX_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    file_index: int
    sha256: str
    def __init__(self, file_index: _Optional[int] = ..., sha256: _Optional[str] = ...) -> None: ...

class FileResult(_message.Message):
    __slots__ = ("file_index", "filename", "status", "document_id", "chunks", "vectors", "stored_bytes", "error_code", "error_message")
    FILE_INDEX_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    CHUNKS_FIELD_NUMBER: _ClassVar[int]
    VECTORS_FIELD_NUMBER: _ClassVar[int]
    STORED_BYTES_FIELD_NUMBER: _ClassVar[int]
    ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    file_index: int
    filename: str
    status: FileStatus
    document_id: str
    chunks: int
    vectors: int
    stored_bytes: int
    error_code: str
    error_message: str
    def __init__(self, file_index: _Optional[int] = ..., filename: _Optional[str] = ..., status: _Optional[_Union[FileStatus, str]] = ..., document_id: _Optional[str] = ..., chunks: _Optional[int] = ..., vectors: _Optional[int] = ..., stored_bytes: _Optional[int] = ..., error_code: _Optional[str] = ..., error_message: _Optional[str] = ...) -> None: ...

class IngestResponse(_message.Message):
    __slots__ = ("request_id", "status", "files", "succeeded", "failed", "storage_used_bytes", "storage_limit_bytes", "stopped_reason", "execution_time_ms")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    SUCCEEDED_FIELD_NUMBER: _ClassVar[int]
    FAILED_FIELD_NUMBER: _ClassVar[int]
    STORAGE_USED_BYTES_FIELD_NUMBER: _ClassVar[int]
    STORAGE_LIMIT_BYTES_FIELD_NUMBER: _ClassVar[int]
    STOPPED_REASON_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    status: IngestStatus
    files: _containers.RepeatedCompositeFieldContainer[FileResult]
    succeeded: int
    failed: int
    storage_used_bytes: int
    storage_limit_bytes: int
    stopped_reason: str
    execution_time_ms: int
    def __init__(self, request_id: _Optional[str] = ..., status: _Optional[_Union[IngestStatus, str]] = ..., files: _Optional[_Iterable[_Union[FileResult, _Mapping]]] = ..., succeeded: _Optional[int] = ..., failed: _Optional[int] = ..., storage_used_bytes: _Optional[int] = ..., storage_limit_bytes: _Optional[int] = ..., stopped_reason: _Optional[str] = ..., execution_time_ms: _Optional[int] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("serving", "pipeline_ready", "queued", "busy")
    SERVING_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_READY_FIELD_NUMBER: _ClassVar[int]
    QUEUED_FIELD_NUMBER: _ClassVar[int]
    BUSY_FIELD_NUMBER: _ClassVar[int]
    serving: bool
    pipeline_ready: bool
    queued: int
    busy: bool
    def __init__(self, serving: _Optional[bool] = ..., pipeline_ready: _Optional[bool] = ..., queued: _Optional[int] = ..., busy: _Optional[bool] = ...) -> None: ...

class ListConversationsRequest(_message.Message):
    __slots__ = ("request_id", "user_id", "limit", "cursor")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    user_id: str
    limit: int
    cursor: str
    def __init__(self, request_id: _Optional[str] = ..., user_id: _Optional[str] = ..., limit: _Optional[int] = ..., cursor: _Optional[str] = ...) -> None: ...

class ConversationSummary(_message.Message):
    __slots__ = ("conversation_id", "conversation_name", "created_at", "last_activity_at", "exchange_count")
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_NAME_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_ACTIVITY_AT_FIELD_NUMBER: _ClassVar[int]
    EXCHANGE_COUNT_FIELD_NUMBER: _ClassVar[int]
    conversation_id: str
    conversation_name: str
    created_at: str
    last_activity_at: str
    exchange_count: int
    def __init__(self, conversation_id: _Optional[str] = ..., conversation_name: _Optional[str] = ..., created_at: _Optional[str] = ..., last_activity_at: _Optional[str] = ..., exchange_count: _Optional[int] = ...) -> None: ...

class ListConversationsResponse(_message.Message):
    __slots__ = ("request_id", "conversations", "next_cursor")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATIONS_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    conversations: _containers.RepeatedCompositeFieldContainer[ConversationSummary]
    next_cursor: str
    def __init__(self, request_id: _Optional[str] = ..., conversations: _Optional[_Iterable[_Union[ConversationSummary, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class ListExchangesRequest(_message.Message):
    __slots__ = ("request_id", "user_id", "conversation_id", "limit", "cursor")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    user_id: str
    conversation_id: str
    limit: int
    cursor: str
    def __init__(self, request_id: _Optional[str] = ..., user_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., limit: _Optional[int] = ..., cursor: _Optional[str] = ...) -> None: ...

class ExchangeRecord(_message.Message):
    __slots__ = ("exchange_id", "query", "asked_at", "answer", "answered_at")
    EXCHANGE_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    ASKED_AT_FIELD_NUMBER: _ClassVar[int]
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    ANSWERED_AT_FIELD_NUMBER: _ClassVar[int]
    exchange_id: str
    query: str
    asked_at: str
    answer: str
    answered_at: str
    def __init__(self, exchange_id: _Optional[str] = ..., query: _Optional[str] = ..., asked_at: _Optional[str] = ..., answer: _Optional[str] = ..., answered_at: _Optional[str] = ...) -> None: ...

class ListExchangesResponse(_message.Message):
    __slots__ = ("request_id", "conversation_id", "conversation_name", "exchanges", "next_cursor")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_NAME_FIELD_NUMBER: _ClassVar[int]
    EXCHANGES_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    conversation_id: str
    conversation_name: str
    exchanges: _containers.RepeatedCompositeFieldContainer[ExchangeRecord]
    next_cursor: str
    def __init__(self, request_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., conversation_name: _Optional[str] = ..., exchanges: _Optional[_Iterable[_Union[ExchangeRecord, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class CodingCaller(_message.Message):
    __slots__ = ("request_id", "user_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    user_id: str
    def __init__(self, request_id: _Optional[str] = ..., user_id: _Optional[str] = ...) -> None: ...

class PageRequest(_message.Message):
    __slots__ = ("caller", "limit", "cursor")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    limit: int
    cursor: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., limit: _Optional[int] = ..., cursor: _Optional[str] = ...) -> None: ...

class ProviderProfile(_message.Message):
    __slots__ = ("provider", "display_name", "credential_state", "model_id", "last_verified_at", "last_error_code", "ready", "state", "detail", "session_expires_at")
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    CREDENTIAL_STATE_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    LAST_VERIFIED_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    READY_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    SESSION_EXPIRES_AT_FIELD_NUMBER: _ClassVar[int]
    provider: str
    display_name: str
    credential_state: str
    model_id: str
    last_verified_at: str
    last_error_code: str
    ready: bool
    state: str
    detail: str
    session_expires_at: str
    def __init__(self, provider: _Optional[str] = ..., display_name: _Optional[str] = ..., credential_state: _Optional[str] = ..., model_id: _Optional[str] = ..., last_verified_at: _Optional[str] = ..., last_error_code: _Optional[str] = ..., ready: _Optional[bool] = ..., state: _Optional[str] = ..., detail: _Optional[str] = ..., session_expires_at: _Optional[str] = ...) -> None: ...

class ActiveProfile(_message.Message):
    __slots__ = ("provider", "model_id", "version", "ready", "label")
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    READY_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    provider: str
    model_id: str
    version: int
    ready: bool
    label: str
    def __init__(self, provider: _Optional[str] = ..., model_id: _Optional[str] = ..., version: _Optional[int] = ..., ready: _Optional[bool] = ..., label: _Optional[str] = ...) -> None: ...

class CodingSettings(_message.Message):
    __slots__ = ("active", "providers", "secure_storage", "storage_description", "user_id", "hosted_enabled")
    ACTIVE_FIELD_NUMBER: _ClassVar[int]
    PROVIDERS_FIELD_NUMBER: _ClassVar[int]
    SECURE_STORAGE_FIELD_NUMBER: _ClassVar[int]
    STORAGE_DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    HOSTED_ENABLED_FIELD_NUMBER: _ClassVar[int]
    active: ActiveProfile
    providers: _containers.RepeatedCompositeFieldContainer[ProviderProfile]
    secure_storage: bool
    storage_description: str
    user_id: str
    hosted_enabled: bool
    def __init__(self, active: _Optional[_Union[ActiveProfile, _Mapping]] = ..., providers: _Optional[_Iterable[_Union[ProviderProfile, _Mapping]]] = ..., secure_storage: _Optional[bool] = ..., storage_description: _Optional[str] = ..., user_id: _Optional[str] = ..., hosted_enabled: _Optional[bool] = ...) -> None: ...

class ListCodingModelsRequest(_message.Message):
    __slots__ = ("caller", "provider")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    provider: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., provider: _Optional[str] = ...) -> None: ...

class CodingModel(_message.Message):
    __slots__ = ("model_id", "display_name", "context_tokens", "output_tokens", "recommended")
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    RECOMMENDED_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    display_name: str
    context_tokens: int
    output_tokens: int
    recommended: bool
    def __init__(self, model_id: _Optional[str] = ..., display_name: _Optional[str] = ..., context_tokens: _Optional[int] = ..., output_tokens: _Optional[int] = ..., recommended: _Optional[bool] = ...) -> None: ...

class ListCodingModelsResponse(_message.Message):
    __slots__ = ("provider", "models", "note")
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODELS_FIELD_NUMBER: _ClassVar[int]
    NOTE_FIELD_NUMBER: _ClassVar[int]
    provider: str
    models: _containers.RepeatedCompositeFieldContainer[CodingModel]
    note: str
    def __init__(self, provider: _Optional[str] = ..., models: _Optional[_Iterable[_Union[CodingModel, _Mapping]]] = ..., note: _Optional[str] = ...) -> None: ...

class SetActiveProfileRequest(_message.Message):
    __slots__ = ("caller", "provider", "model_id", "expected_version")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_VERSION_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    provider: str
    model_id: str
    expected_version: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., provider: _Optional[str] = ..., model_id: _Optional[str] = ..., expected_version: _Optional[int] = ...) -> None: ...

class PutCredentialRequest(_message.Message):
    __slots__ = ("caller", "provider", "api_key", "session_only", "model_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    API_KEY_FIELD_NUMBER: _ClassVar[int]
    SESSION_ONLY_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    provider: str
    api_key: str
    session_only: bool
    model_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., provider: _Optional[str] = ..., api_key: _Optional[str] = ..., session_only: _Optional[bool] = ..., model_id: _Optional[str] = ...) -> None: ...

class ProviderRequest(_message.Message):
    __slots__ = ("caller", "provider")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    provider: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., provider: _Optional[str] = ...) -> None: ...

class CredentialStatus(_message.Message):
    __slots__ = ("provider", "credential_state", "session_expires_at", "runs_stopped")
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    CREDENTIAL_STATE_FIELD_NUMBER: _ClassVar[int]
    SESSION_EXPIRES_AT_FIELD_NUMBER: _ClassVar[int]
    RUNS_STOPPED_FIELD_NUMBER: _ClassVar[int]
    provider: str
    credential_state: str
    session_expires_at: str
    runs_stopped: int
    def __init__(self, provider: _Optional[str] = ..., credential_state: _Optional[str] = ..., session_expires_at: _Optional[str] = ..., runs_stopped: _Optional[int] = ...) -> None: ...

class TestConnectionRequest(_message.Message):
    __slots__ = ("caller", "provider", "model_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    provider: str
    model_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., provider: _Optional[str] = ..., model_id: _Optional[str] = ...) -> None: ...

class TestConnectionResponse(_message.Message):
    __slots__ = ("ok", "category", "message", "billable", "context_tokens", "output_tokens")
    OK_FIELD_NUMBER: _ClassVar[int]
    CATEGORY_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    BILLABLE_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    category: str
    message: str
    billable: bool
    context_tokens: int
    output_tokens: int
    def __init__(self, ok: _Optional[bool] = ..., category: _Optional[str] = ..., message: _Optional[str] = ..., billable: _Optional[bool] = ..., context_tokens: _Optional[int] = ..., output_tokens: _Optional[int] = ...) -> None: ...

class HardwareFact(_message.Message):
    __slots__ = ("name", "value", "measured")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    MEASURED_FIELD_NUMBER: _ClassVar[int]
    name: str
    value: str
    measured: bool
    def __init__(self, name: _Optional[str] = ..., value: _Optional[str] = ..., measured: _Optional[bool] = ...) -> None: ...

class LocalRecommendation(_message.Message):
    __slots__ = ("model_key", "display_name", "repository", "revision", "filename", "size_bytes", "sha256", "license", "license_url", "context_tokens", "max_output_tokens", "placement", "destination", "state", "fits", "hardware", "reasons", "warnings", "free_disk_bytes", "active_download_id")
    MODEL_KEY_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    REPOSITORY_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    LICENSE_FIELD_NUMBER: _ClassVar[int]
    LICENSE_URL_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_OUTPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    DESTINATION_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    FITS_FIELD_NUMBER: _ClassVar[int]
    HARDWARE_FIELD_NUMBER: _ClassVar[int]
    REASONS_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    FREE_DISK_BYTES_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_DOWNLOAD_ID_FIELD_NUMBER: _ClassVar[int]
    model_key: str
    display_name: str
    repository: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str
    license: str
    license_url: str
    context_tokens: int
    max_output_tokens: int
    placement: str
    destination: str
    state: str
    fits: bool
    hardware: _containers.RepeatedCompositeFieldContainer[HardwareFact]
    reasons: _containers.RepeatedScalarFieldContainer[str]
    warnings: _containers.RepeatedScalarFieldContainer[str]
    free_disk_bytes: int
    active_download_id: str
    def __init__(self, model_key: _Optional[str] = ..., display_name: _Optional[str] = ..., repository: _Optional[str] = ..., revision: _Optional[str] = ..., filename: _Optional[str] = ..., size_bytes: _Optional[int] = ..., sha256: _Optional[str] = ..., license: _Optional[str] = ..., license_url: _Optional[str] = ..., context_tokens: _Optional[int] = ..., max_output_tokens: _Optional[int] = ..., placement: _Optional[str] = ..., destination: _Optional[str] = ..., state: _Optional[str] = ..., fits: _Optional[bool] = ..., hardware: _Optional[_Iterable[_Union[HardwareFact, _Mapping]]] = ..., reasons: _Optional[_Iterable[str]] = ..., warnings: _Optional[_Iterable[str]] = ..., free_disk_bytes: _Optional[int] = ..., active_download_id: _Optional[str] = ...) -> None: ...

class StartDownloadRequest(_message.Message):
    __slots__ = ("caller", "model_key", "client_request_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    MODEL_KEY_FIELD_NUMBER: _ClassVar[int]
    CLIENT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    model_key: str
    client_request_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., model_key: _Optional[str] = ..., client_request_id: _Optional[str] = ...) -> None: ...

class DownloadRequest(_message.Message):
    __slots__ = ("caller", "download_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    DOWNLOAD_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    download_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., download_id: _Optional[str] = ...) -> None: ...

class DownloadStatus(_message.Message):
    __slots__ = ("download_id", "model_key", "state", "bytes_done", "bytes_total", "error_code", "message", "started_at", "finished_at", "resumed")
    DOWNLOAD_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_KEY_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    BYTES_DONE_FIELD_NUMBER: _ClassVar[int]
    BYTES_TOTAL_FIELD_NUMBER: _ClassVar[int]
    ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    FINISHED_AT_FIELD_NUMBER: _ClassVar[int]
    RESUMED_FIELD_NUMBER: _ClassVar[int]
    download_id: str
    model_key: str
    state: str
    bytes_done: int
    bytes_total: int
    error_code: str
    message: str
    started_at: str
    finished_at: str
    resumed: bool
    def __init__(self, download_id: _Optional[str] = ..., model_key: _Optional[str] = ..., state: _Optional[str] = ..., bytes_done: _Optional[int] = ..., bytes_total: _Optional[int] = ..., error_code: _Optional[str] = ..., message: _Optional[str] = ..., started_at: _Optional[str] = ..., finished_at: _Optional[str] = ..., resumed: _Optional[bool] = ...) -> None: ...

class Root(_message.Message):
    __slots__ = ("root_id", "display_name", "location", "available", "granted_at")
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    LOCATION_FIELD_NUMBER: _ClassVar[int]
    AVAILABLE_FIELD_NUMBER: _ClassVar[int]
    GRANTED_AT_FIELD_NUMBER: _ClassVar[int]
    root_id: str
    display_name: str
    location: str
    available: bool
    granted_at: str
    def __init__(self, root_id: _Optional[str] = ..., display_name: _Optional[str] = ..., location: _Optional[str] = ..., available: _Optional[bool] = ..., granted_at: _Optional[str] = ...) -> None: ...

class ListRootsResponse(_message.Message):
    __slots__ = ("roots", "grant_command")
    ROOTS_FIELD_NUMBER: _ClassVar[int]
    GRANT_COMMAND_FIELD_NUMBER: _ClassVar[int]
    roots: _containers.RepeatedCompositeFieldContainer[Root]
    grant_command: str
    def __init__(self, roots: _Optional[_Iterable[_Union[Root, _Mapping]]] = ..., grant_command: _Optional[str] = ...) -> None: ...

class ListRootEntriesRequest(_message.Message):
    __slots__ = ("caller", "root_id", "path")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    root_id: str
    path: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., root_id: _Optional[str] = ..., path: _Optional[str] = ...) -> None: ...

class RootEntry(_message.Message):
    __slots__ = ("name", "path", "is_workspace", "has_git")
    NAME_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    IS_WORKSPACE_FIELD_NUMBER: _ClassVar[int]
    HAS_GIT_FIELD_NUMBER: _ClassVar[int]
    name: str
    path: str
    is_workspace: bool
    has_git: bool
    def __init__(self, name: _Optional[str] = ..., path: _Optional[str] = ..., is_workspace: _Optional[bool] = ..., has_git: _Optional[bool] = ...) -> None: ...

class ListRootEntriesResponse(_message.Message):
    __slots__ = ("root_id", "path", "entries", "truncated")
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    ENTRIES_FIELD_NUMBER: _ClassVar[int]
    TRUNCATED_FIELD_NUMBER: _ClassVar[int]
    root_id: str
    path: str
    entries: _containers.RepeatedCompositeFieldContainer[RootEntry]
    truncated: bool
    def __init__(self, root_id: _Optional[str] = ..., path: _Optional[str] = ..., entries: _Optional[_Iterable[_Union[RootEntry, _Mapping]]] = ..., truncated: _Optional[bool] = ...) -> None: ...

class Workspace(_message.Message):
    __slots__ = ("workspace_id", "kind", "state", "display_name", "location", "root_id", "relative_path", "revision", "git_branch", "git_head", "git_detached", "has_git", "created_at", "last_opened_at", "consents", "pending_proposals", "warnings", "session_count")
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    DISPLAY_NAME_FIELD_NUMBER: _ClassVar[int]
    LOCATION_FIELD_NUMBER: _ClassVar[int]
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    RELATIVE_PATH_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    GIT_BRANCH_FIELD_NUMBER: _ClassVar[int]
    GIT_HEAD_FIELD_NUMBER: _ClassVar[int]
    GIT_DETACHED_FIELD_NUMBER: _ClassVar[int]
    HAS_GIT_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_OPENED_AT_FIELD_NUMBER: _ClassVar[int]
    CONSENTS_FIELD_NUMBER: _ClassVar[int]
    PENDING_PROPOSALS_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    SESSION_COUNT_FIELD_NUMBER: _ClassVar[int]
    workspace_id: str
    kind: str
    state: str
    display_name: str
    location: str
    root_id: str
    relative_path: str
    revision: int
    git_branch: str
    git_head: str
    git_detached: bool
    has_git: bool
    created_at: str
    last_opened_at: str
    consents: _containers.RepeatedScalarFieldContainer[str]
    pending_proposals: int
    warnings: _containers.RepeatedScalarFieldContainer[str]
    session_count: int
    def __init__(self, workspace_id: _Optional[str] = ..., kind: _Optional[str] = ..., state: _Optional[str] = ..., display_name: _Optional[str] = ..., location: _Optional[str] = ..., root_id: _Optional[str] = ..., relative_path: _Optional[str] = ..., revision: _Optional[int] = ..., git_branch: _Optional[str] = ..., git_head: _Optional[str] = ..., git_detached: _Optional[bool] = ..., has_git: _Optional[bool] = ..., created_at: _Optional[str] = ..., last_opened_at: _Optional[str] = ..., consents: _Optional[_Iterable[str]] = ..., pending_proposals: _Optional[int] = ..., warnings: _Optional[_Iterable[str]] = ..., session_count: _Optional[int] = ...) -> None: ...

class ListWorkspacesResponse(_message.Message):
    __slots__ = ("workspaces", "next_cursor")
    WORKSPACES_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    workspaces: _containers.RepeatedCompositeFieldContainer[Workspace]
    next_cursor: str
    def __init__(self, workspaces: _Optional[_Iterable[_Union[Workspace, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class CreateWorkspaceRequest(_message.Message):
    __slots__ = ("caller", "kind", "root_id", "path", "name", "client_request_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    CLIENT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    kind: str
    root_id: str
    path: str
    name: str
    client_request_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., kind: _Optional[str] = ..., root_id: _Optional[str] = ..., path: _Optional[str] = ..., name: _Optional[str] = ..., client_request_id: _Optional[str] = ...) -> None: ...

class WorkspaceRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "confirm")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    CONFIRM_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    confirm: bool
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., confirm: _Optional[bool] = ...) -> None: ...

class PromoteWorkspaceRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "root_id", "path", "name", "expected_revision")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    ROOT_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_REVISION_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    root_id: str
    path: str
    name: str
    expected_revision: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., root_id: _Optional[str] = ..., path: _Optional[str] = ..., name: _Optional[str] = ..., expected_revision: _Optional[int] = ...) -> None: ...

class ExportResponse(_message.Message):
    __slots__ = ("filename", "data", "files", "skipped")
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_FIELD_NUMBER: _ClassVar[int]
    filename: str
    data: bytes
    files: int
    skipped: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, filename: _Optional[str] = ..., data: _Optional[bytes] = ..., files: _Optional[int] = ..., skipped: _Optional[_Iterable[str]] = ...) -> None: ...

class SetConsentRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "provider", "granted")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    GRANTED_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    provider: str
    granted: bool
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., provider: _Optional[str] = ..., granted: _Optional[bool] = ...) -> None: ...

class GetTreeRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "path", "cursor", "limit")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    path: str
    cursor: str
    limit: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., path: _Optional[str] = ..., cursor: _Optional[str] = ..., limit: _Optional[int] = ...) -> None: ...

class TreeEntry(_message.Message):
    __slots__ = ("name", "path", "is_dir", "size_bytes", "excluded")
    NAME_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    IS_DIR_FIELD_NUMBER: _ClassVar[int]
    SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    EXCLUDED_FIELD_NUMBER: _ClassVar[int]
    name: str
    path: str
    is_dir: bool
    size_bytes: int
    excluded: bool
    def __init__(self, name: _Optional[str] = ..., path: _Optional[str] = ..., is_dir: _Optional[bool] = ..., size_bytes: _Optional[int] = ..., excluded: _Optional[bool] = ...) -> None: ...

class GetTreeResponse(_message.Message):
    __slots__ = ("path", "entries", "next_cursor")
    PATH_FIELD_NUMBER: _ClassVar[int]
    ENTRIES_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    path: str
    entries: _containers.RepeatedCompositeFieldContainer[TreeEntry]
    next_cursor: str
    def __init__(self, path: _Optional[str] = ..., entries: _Optional[_Iterable[_Union[TreeEntry, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class GetFileRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "path", "session_id", "changeset_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    path: str
    session_id: str
    changeset_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., path: _Optional[str] = ..., session_id: _Optional[str] = ..., changeset_id: _Optional[str] = ...) -> None: ...

class FileContent(_message.Message):
    __slots__ = ("path", "content", "sha256", "size_bytes", "truncated", "binary", "pending", "language")
    PATH_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    TRUNCATED_FIELD_NUMBER: _ClassVar[int]
    BINARY_FIELD_NUMBER: _ClassVar[int]
    PENDING_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    path: str
    content: str
    sha256: str
    size_bytes: int
    truncated: bool
    binary: bool
    pending: bool
    language: str
    def __init__(self, path: _Optional[str] = ..., content: _Optional[str] = ..., sha256: _Optional[str] = ..., size_bytes: _Optional[int] = ..., truncated: _Optional[bool] = ..., binary: _Optional[bool] = ..., pending: _Optional[bool] = ..., language: _Optional[str] = ...) -> None: ...

class SearchFilesRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "query", "limit")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    query: str
    limit: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., query: _Optional[str] = ..., limit: _Optional[int] = ...) -> None: ...

class SearchHit(_message.Message):
    __slots__ = ("path", "line", "text")
    PATH_FIELD_NUMBER: _ClassVar[int]
    LINE_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    path: str
    line: int
    text: str
    def __init__(self, path: _Optional[str] = ..., line: _Optional[int] = ..., text: _Optional[str] = ...) -> None: ...

class SearchFilesResponse(_message.Message):
    __slots__ = ("hits", "truncated", "engine")
    HITS_FIELD_NUMBER: _ClassVar[int]
    TRUNCATED_FIELD_NUMBER: _ClassVar[int]
    ENGINE_FIELD_NUMBER: _ClassVar[int]
    hits: _containers.RepeatedCompositeFieldContainer[SearchHit]
    truncated: bool
    engine: str
    def __init__(self, hits: _Optional[_Iterable[_Union[SearchHit, _Mapping]]] = ..., truncated: _Optional[bool] = ..., engine: _Optional[str] = ...) -> None: ...

class CodingSession(_message.Message):
    __slots__ = ("session_id", "workspace_id", "title", "status", "created_at", "updated_at", "active_run_id", "pending_changeset_id", "current_work")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_RUN_ID_FIELD_NUMBER: _ClassVar[int]
    PENDING_CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    CURRENT_WORK_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    workspace_id: str
    title: str
    status: str
    created_at: str
    updated_at: str
    active_run_id: str
    pending_changeset_id: str
    current_work: str
    def __init__(self, session_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., title: _Optional[str] = ..., status: _Optional[str] = ..., created_at: _Optional[str] = ..., updated_at: _Optional[str] = ..., active_run_id: _Optional[str] = ..., pending_changeset_id: _Optional[str] = ..., current_work: _Optional[str] = ...) -> None: ...

class ListSessionsRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "limit", "cursor")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    limit: int
    cursor: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., limit: _Optional[int] = ..., cursor: _Optional[str] = ...) -> None: ...

class ListSessionsResponse(_message.Message):
    __slots__ = ("sessions", "next_cursor")
    SESSIONS_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    sessions: _containers.RepeatedCompositeFieldContainer[CodingSession]
    next_cursor: str
    def __init__(self, sessions: _Optional[_Iterable[_Union[CodingSession, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class CreateSessionRequest(_message.Message):
    __slots__ = ("caller", "workspace_id", "title", "client_request_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    CLIENT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    workspace_id: str
    title: str
    client_request_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., workspace_id: _Optional[str] = ..., title: _Optional[str] = ..., client_request_id: _Optional[str] = ...) -> None: ...

class SessionRequest(_message.Message):
    __slots__ = ("caller", "session_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    session_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., session_id: _Optional[str] = ...) -> None: ...

class ResponseSegment(_message.Message):
    __slots__ = ("kind", "text", "artifact_id", "language", "code")
    KIND_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    ARTIFACT_ID_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    CODE_FIELD_NUMBER: _ClassVar[int]
    kind: str
    text: str
    artifact_id: str
    language: str
    code: str
    def __init__(self, kind: _Optional[str] = ..., text: _Optional[str] = ..., artifact_id: _Optional[str] = ..., language: _Optional[str] = ..., code: _Optional[str] = ...) -> None: ...

class HistoryItem(_message.Message):
    __slots__ = ("history_id", "request", "response", "segments", "status", "created_at", "completed_at", "provider", "model_id", "run_id", "changeset_id", "error_code", "files")
    HISTORY_ID_FIELD_NUMBER: _ClassVar[int]
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    RESPONSE_FIELD_NUMBER: _ClassVar[int]
    SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    COMPLETED_AT_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    history_id: str
    request: str
    response: str
    segments: _containers.RepeatedCompositeFieldContainer[ResponseSegment]
    status: str
    created_at: str
    completed_at: str
    provider: str
    model_id: str
    run_id: str
    changeset_id: str
    error_code: str
    files: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, history_id: _Optional[str] = ..., request: _Optional[str] = ..., response: _Optional[str] = ..., segments: _Optional[_Iterable[_Union[ResponseSegment, _Mapping]]] = ..., status: _Optional[str] = ..., created_at: _Optional[str] = ..., completed_at: _Optional[str] = ..., provider: _Optional[str] = ..., model_id: _Optional[str] = ..., run_id: _Optional[str] = ..., changeset_id: _Optional[str] = ..., error_code: _Optional[str] = ..., files: _Optional[_Iterable[str]] = ...) -> None: ...

class ListHistoryRequest(_message.Message):
    __slots__ = ("caller", "session_id", "limit", "cursor")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    CURSOR_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    session_id: str
    limit: int
    cursor: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., session_id: _Optional[str] = ..., limit: _Optional[int] = ..., cursor: _Optional[str] = ...) -> None: ...

class ListHistoryResponse(_message.Message):
    __slots__ = ("items", "next_cursor")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    NEXT_CURSOR_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[HistoryItem]
    next_cursor: str
    def __init__(self, items: _Optional[_Iterable[_Union[HistoryItem, _Mapping]]] = ..., next_cursor: _Optional[str] = ...) -> None: ...

class CreateSnapshotRequest(_message.Message):
    __slots__ = ("caller", "session_id", "label")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    session_id: str
    label: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., session_id: _Optional[str] = ..., label: _Optional[str] = ...) -> None: ...

class SnapshotRecord(_message.Message):
    __slots__ = ("snapshot_id", "session_id", "label", "created_at", "summary")
    SNAPSHOT_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    SUMMARY_FIELD_NUMBER: _ClassVar[int]
    snapshot_id: str
    session_id: str
    label: str
    created_at: str
    summary: str
    def __init__(self, snapshot_id: _Optional[str] = ..., session_id: _Optional[str] = ..., label: _Optional[str] = ..., created_at: _Optional[str] = ..., summary: _Optional[str] = ...) -> None: ...

class SubmitTurnRequest(_message.Message):
    __slots__ = ("caller", "session_id", "client_request_id", "task", "attachment_refs", "expected_workspace_revision", "expected_profile_version")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    CLIENT_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    TASK_FIELD_NUMBER: _ClassVar[int]
    ATTACHMENT_REFS_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_WORKSPACE_REVISION_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_PROFILE_VERSION_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    session_id: str
    client_request_id: str
    task: str
    attachment_refs: _containers.RepeatedScalarFieldContainer[str]
    expected_workspace_revision: int
    expected_profile_version: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., session_id: _Optional[str] = ..., client_request_id: _Optional[str] = ..., task: _Optional[str] = ..., attachment_refs: _Optional[_Iterable[str]] = ..., expected_workspace_revision: _Optional[int] = ..., expected_profile_version: _Optional[int] = ...) -> None: ...

class RunStatus(_message.Message):
    __slots__ = ("run_id", "session_id", "status", "provider", "model_id", "profile_version", "correlation_id", "history_id", "changeset_id", "error_code", "message", "created_at", "finished_at", "cancel_requested", "last_sequence", "deduplicated")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    PROFILE_VERSION_FIELD_NUMBER: _ClassVar[int]
    CORRELATION_ID_FIELD_NUMBER: _ClassVar[int]
    HISTORY_ID_FIELD_NUMBER: _ClassVar[int]
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    ERROR_CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    FINISHED_AT_FIELD_NUMBER: _ClassVar[int]
    CANCEL_REQUESTED_FIELD_NUMBER: _ClassVar[int]
    LAST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    DEDUPLICATED_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    session_id: str
    status: str
    provider: str
    model_id: str
    profile_version: int
    correlation_id: str
    history_id: str
    changeset_id: str
    error_code: str
    message: str
    created_at: str
    finished_at: str
    cancel_requested: bool
    last_sequence: int
    deduplicated: bool
    def __init__(self, run_id: _Optional[str] = ..., session_id: _Optional[str] = ..., status: _Optional[str] = ..., provider: _Optional[str] = ..., model_id: _Optional[str] = ..., profile_version: _Optional[int] = ..., correlation_id: _Optional[str] = ..., history_id: _Optional[str] = ..., changeset_id: _Optional[str] = ..., error_code: _Optional[str] = ..., message: _Optional[str] = ..., created_at: _Optional[str] = ..., finished_at: _Optional[str] = ..., cancel_requested: _Optional[bool] = ..., last_sequence: _Optional[int] = ..., deduplicated: _Optional[bool] = ...) -> None: ...

class RunRequest(_message.Message):
    __slots__ = ("caller", "run_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    run_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., run_id: _Optional[str] = ...) -> None: ...

class RunEvent(_message.Message):
    __slots__ = ("sequence", "run_id", "type", "created_at", "text", "status", "paths", "terminal")
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    PATHS_FIELD_NUMBER: _ClassVar[int]
    TERMINAL_FIELD_NUMBER: _ClassVar[int]
    sequence: int
    run_id: str
    type: str
    created_at: str
    text: str
    status: str
    paths: _containers.RepeatedScalarFieldContainer[str]
    terminal: bool
    def __init__(self, sequence: _Optional[int] = ..., run_id: _Optional[str] = ..., type: _Optional[str] = ..., created_at: _Optional[str] = ..., text: _Optional[str] = ..., status: _Optional[str] = ..., paths: _Optional[_Iterable[str]] = ..., terminal: _Optional[bool] = ...) -> None: ...

class ListRunEventsRequest(_message.Message):
    __slots__ = ("caller", "run_id", "after_sequence", "limit")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    AFTER_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    run_id: str
    after_sequence: int
    limit: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., run_id: _Optional[str] = ..., after_sequence: _Optional[int] = ..., limit: _Optional[int] = ...) -> None: ...

class ListRunEventsResponse(_message.Message):
    __slots__ = ("events", "run", "terminal", "cursor_expired")
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    RUN_FIELD_NUMBER: _ClassVar[int]
    TERMINAL_FIELD_NUMBER: _ClassVar[int]
    CURSOR_EXPIRED_FIELD_NUMBER: _ClassVar[int]
    events: _containers.RepeatedCompositeFieldContainer[RunEvent]
    run: RunStatus
    terminal: bool
    cursor_expired: bool
    def __init__(self, events: _Optional[_Iterable[_Union[RunEvent, _Mapping]]] = ..., run: _Optional[_Union[RunStatus, _Mapping]] = ..., terminal: _Optional[bool] = ..., cursor_expired: _Optional[bool] = ...) -> None: ...

class FileChange(_message.Message):
    __slots__ = ("path", "operation", "new_path", "additions", "deletions", "diff", "before_sha256", "after_sha256", "state", "warnings")
    PATH_FIELD_NUMBER: _ClassVar[int]
    OPERATION_FIELD_NUMBER: _ClassVar[int]
    NEW_PATH_FIELD_NUMBER: _ClassVar[int]
    ADDITIONS_FIELD_NUMBER: _ClassVar[int]
    DELETIONS_FIELD_NUMBER: _ClassVar[int]
    DIFF_FIELD_NUMBER: _ClassVar[int]
    BEFORE_SHA256_FIELD_NUMBER: _ClassVar[int]
    AFTER_SHA256_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    path: str
    operation: str
    new_path: str
    additions: int
    deletions: int
    diff: str
    before_sha256: str
    after_sha256: str
    state: str
    warnings: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, path: _Optional[str] = ..., operation: _Optional[str] = ..., new_path: _Optional[str] = ..., additions: _Optional[int] = ..., deletions: _Optional[int] = ..., diff: _Optional[str] = ..., before_sha256: _Optional[str] = ..., after_sha256: _Optional[str] = ..., state: _Optional[str] = ..., warnings: _Optional[_Iterable[str]] = ...) -> None: ...

class Changeset(_message.Message):
    __slots__ = ("changeset_id", "session_id", "workspace_id", "revision", "state", "summary", "files", "warnings", "created_at", "updated_at", "executed", "can_undo", "conflicts")
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    SUMMARY_FIELD_NUMBER: _ClassVar[int]
    FILES_FIELD_NUMBER: _ClassVar[int]
    WARNINGS_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    EXECUTED_FIELD_NUMBER: _ClassVar[int]
    CAN_UNDO_FIELD_NUMBER: _ClassVar[int]
    CONFLICTS_FIELD_NUMBER: _ClassVar[int]
    changeset_id: str
    session_id: str
    workspace_id: str
    revision: int
    state: str
    summary: str
    files: _containers.RepeatedCompositeFieldContainer[FileChange]
    warnings: _containers.RepeatedScalarFieldContainer[str]
    created_at: str
    updated_at: str
    executed: bool
    can_undo: bool
    conflicts: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, changeset_id: _Optional[str] = ..., session_id: _Optional[str] = ..., workspace_id: _Optional[str] = ..., revision: _Optional[int] = ..., state: _Optional[str] = ..., summary: _Optional[str] = ..., files: _Optional[_Iterable[_Union[FileChange, _Mapping]]] = ..., warnings: _Optional[_Iterable[str]] = ..., created_at: _Optional[str] = ..., updated_at: _Optional[str] = ..., executed: _Optional[bool] = ..., can_undo: _Optional[bool] = ..., conflicts: _Optional[_Iterable[str]] = ...) -> None: ...

class ChangesetRequest(_message.Message):
    __slots__ = ("caller", "changeset_id")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    changeset_id: str
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., changeset_id: _Optional[str] = ...) -> None: ...

class ChangesetActionRequest(_message.Message):
    __slots__ = ("caller", "changeset_id", "revision")
    CALLER_FIELD_NUMBER: _ClassVar[int]
    CHANGESET_ID_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    caller: CodingCaller
    changeset_id: str
    revision: int
    def __init__(self, caller: _Optional[_Union[CodingCaller, _Mapping]] = ..., changeset_id: _Optional[str] = ..., revision: _Optional[int] = ...) -> None: ...
