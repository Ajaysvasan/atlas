package com.fyp.atlas.controller;

import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Pattern;

import com.fyp.atlas.coding.CodingBody;
import com.fyp.atlas.coding.ProtoMaps;
import com.fyp.atlas.exception.ApiException;
import com.fyp.atlas.exception.CodingApiException;
import com.fyp.atlas.grpc.CodingGrpcClient;
import com.fyp.atlas.grpc.v1.ChangesetActionRequest;
import com.fyp.atlas.grpc.v1.ChangesetRequest;
import com.fyp.atlas.grpc.v1.CodingCaller;
import com.fyp.atlas.grpc.v1.CreateSessionRequest;
import com.fyp.atlas.grpc.v1.CreateSnapshotRequest;
import com.fyp.atlas.grpc.v1.CreateWorkspaceRequest;
import com.fyp.atlas.grpc.v1.DownloadRequest;
import com.fyp.atlas.grpc.v1.ExportResponse;
import com.fyp.atlas.grpc.v1.GetFileRequest;
import com.fyp.atlas.grpc.v1.GetTreeRequest;
import com.fyp.atlas.grpc.v1.ListCodingModelsRequest;
import com.fyp.atlas.grpc.v1.ListHistoryRequest;
import com.fyp.atlas.grpc.v1.ListRootEntriesRequest;
import com.fyp.atlas.grpc.v1.ListRunEventsRequest;
import com.fyp.atlas.grpc.v1.ListSessionsRequest;
import com.fyp.atlas.grpc.v1.PageRequest;
import com.fyp.atlas.grpc.v1.PromoteWorkspaceRequest;
import com.fyp.atlas.grpc.v1.ProviderRequest;
import com.fyp.atlas.grpc.v1.PutCredentialRequest;
import com.fyp.atlas.grpc.v1.RunRequest;
import com.fyp.atlas.grpc.v1.SearchFilesRequest;
import com.fyp.atlas.grpc.v1.SessionRequest;
import com.fyp.atlas.grpc.v1.SetActiveProfileRequest;
import com.fyp.atlas.grpc.v1.SetConsentRequest;
import com.fyp.atlas.grpc.v1.StartDownloadRequest;
import com.fyp.atlas.grpc.v1.SubmitTurnRequest;
import com.fyp.atlas.grpc.v1.TestConnectionRequest;
import com.fyp.atlas.grpc.v1.WorkspaceRequest;
import com.fyp.atlas.security.AuthenticatedUser;
import com.fyp.atlas.web.RequestCorrelation;
import jakarta.servlet.http.HttpServletRequest;
import tools.jackson.databind.JsonNode;

import org.springframework.http.ContentDisposition;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.Authentication;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * The Coding section's REST surface, one route per CodingService RPC (see BACKEND.md for the table). The caller
 * is always the verified token's subject; bodies are read against per-route allowlists, and nothing here ever
 * talks to a model provider: Java only relays to the authenticated Python coding layer.
 */
@RestController
@RequestMapping("/coding")
public class CodingController {

	static final Set<String> PROVIDERS = Set.of("local", "anthropic", "openai", "gemini", "scripted");
	static final Set<String> HOSTED = Set.of("anthropic", "openai", "gemini");
	private static final Pattern CLIENT_ID = Pattern.compile("[A-Za-z0-9._:-]{8,80}");
	private static final int MAX_TASK = 20_000;
	private static final int MAX_PATH = 1024;

	private final CodingGrpcClient coding;

	public CodingController(CodingGrpcClient coding) {
		this.coding = coding;
	}

	private record Caller(CodingCaller proto, String requestId) {
	}

	private static Caller caller(Authentication authentication, HttpServletRequest request) {
		UUID user = AuthenticatedUser.id(authentication);
		String requestId = RequestCorrelation.of(request);
		return new Caller(CodingCaller.newBuilder().setRequestId(requestId).setUserId(user.toString()).build(),
				requestId);
	}

	private static String id(String value, String what) {
		try {
			return UUID.fromString(value).toString().equals(value.toLowerCase()) ? value.toLowerCase() : notFound(what);
		}
		catch (IllegalArgumentException error) {
			return notFound(what);
		}
	}

	private static String notFound(String what) {
		throw new CodingApiException(HttpStatus.NOT_FOUND, "CODING_NOT_FOUND", "No such " + what + ".", null, null);
	}

	private static String provider(String value) {
		if (!PROVIDERS.contains(value)) {
			throw ApiException.validation(Map.of("provider", "must be one of " + String.join(", ", PROVIDERS)));
		}
		return value;
	}

	private static String clientId(String value, boolean required) {
		if ((value == null || value.isEmpty()) && !required) {
			return "";
		}
		if (value == null || !CLIENT_ID.matcher(value).matches()) {
			throw ApiException.validation(Map.of("clientRequestId", "8-80 letters, digits, '.', '_', ':' or '-'"));
		}
		return value;
	}

	private static int limit(String raw) {
		if (raw == null || raw.isBlank()) {
			return 0;
		}
		try {
			int value = Integer.parseInt(raw);
			if (value < 1 || value > 500) {
				throw new NumberFormatException();
			}
			return value;
		}
		catch (NumberFormatException error) {
			throw ApiException.validation(Map.of("limit", "must be a whole number from 1 to 500"));
		}
	}

	private static long after(String raw) {
		if (raw == null || raw.isBlank()) {
			return 0;
		}
		try {
			long value = Long.parseLong(raw);
			if (value < 0) {
				throw new NumberFormatException();
			}
			return value;
		}
		catch (NumberFormatException error) {
			throw ApiException.validation(Map.of("after", "must be a non-negative whole number"));
		}
	}

	private static String param(String raw, String name, int max) {
		String value = raw == null ? "" : raw;
		if (value.length() > max) {
			throw ApiException.validation(Map.of(name, "must be at most " + max + " characters"));
		}
		return value;
	}

	// ================================================================== settings and providers

	@GetMapping("/settings")
	public Map<String, Object> settings(Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getSettings(c.proto())));
	}

	@PutMapping("/settings/active")
	public Map<String, Object> setActive(@RequestBody(required = false) JsonNode json, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "provider", "modelId", "expectedVersion");
		SetActiveProfileRequest rpc = SetActiveProfileRequest.newBuilder().setCaller(c.proto())
			.setProvider(provider(body.required("provider", 20)))
			.setModelId(body.required("modelId", 200))
			.setExpectedVersion(body.number("expectedVersion"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.setActiveProfile(rpc)));
	}

	@GetMapping("/providers/{provider}/models")
	public Map<String, Object> models(@PathVariable String provider, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ListCodingModelsRequest rpc = ListCodingModelsRequest.newBuilder().setCaller(c.proto())
			.setProvider(provider(provider)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.listModels(rpc)));
	}

	/** Write-only: the key goes to Python in this one authenticated call and is never returned or logged. */
	@PutMapping("/providers/{provider}/credential")
	public Map<String, Object> putCredential(@PathVariable String provider,
			@RequestBody(required = false) JsonNode json, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		if (!HOSTED.contains(provider)) {
			throw ApiException.validation(Map.of("provider", "keys are stored for anthropic, openai or gemini only"));
		}
		CodingBody body = CodingBody.of(json, "apiKey", "sessionOnly", "modelId");
		PutCredentialRequest rpc = PutCredentialRequest.newBuilder().setCaller(c.proto()).setProvider(provider)
			.setApiKey(body.required("apiKey", 512))
			.setSessionOnly(body.flag("sessionOnly"))
			.setModelId(body.text("modelId", 200))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.putCredential(rpc)));
	}

	@DeleteMapping("/providers/{provider}/credential")
	public Map<String, Object> deleteCredential(@PathVariable String provider, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		ProviderRequest rpc = ProviderRequest.newBuilder().setCaller(c.proto()).setProvider(provider(provider)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.deleteCredential(rpc)));
	}

	@PostMapping("/providers/{provider}/test")
	public Map<String, Object> testConnection(@PathVariable String provider,
			@RequestBody(required = false) JsonNode json, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "modelId");
		TestConnectionRequest rpc = TestConnectionRequest.newBuilder().setCaller(c.proto())
			.setProvider(provider(provider)).setModelId(body.text("modelId", 200)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.testConnection(rpc)));
	}

	// ================================================================== local model

	@GetMapping("/local/recommendation")
	public Map<String, Object> recommendation(Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD,
				s -> s.getLocalRecommendation(c.proto())));
	}

	@PostMapping("/local/downloads")
	public ResponseEntity<Map<String, Object>> startDownload(@RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "modelKey", "clientRequestId");
		StartDownloadRequest rpc = StartDownloadRequest.newBuilder().setCaller(c.proto())
			.setModelKey(body.text("modelKey", 200))
			.setClientRequestId(clientId(body.text("clientRequestId", 80), false))
			.build();
		return ResponseEntity.status(HttpStatus.ACCEPTED)
			.body(ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.startDownload(rpc))));
	}

	@GetMapping("/local/downloads/{downloadId}")
	public Map<String, Object> download(@PathVariable String downloadId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		DownloadRequest rpc = DownloadRequest.newBuilder().setCaller(c.proto()).setDownloadId(id(downloadId, "download"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getDownload(rpc)));
	}

	@PostMapping("/local/downloads/{downloadId}/cancel")
	public Map<String, Object> cancelDownload(@PathVariable String downloadId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		DownloadRequest rpc = DownloadRequest.newBuilder().setCaller(c.proto()).setDownloadId(id(downloadId, "download"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.cancelDownload(rpc)));
	}

	@PostMapping("/local/downloads/{downloadId}/retry")
	public Map<String, Object> retryDownload(@PathVariable String downloadId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		DownloadRequest rpc = DownloadRequest.newBuilder().setCaller(c.proto()).setDownloadId(id(downloadId, "download"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.retryDownload(rpc)));
	}

	// ================================================================== roots and workspaces

	@GetMapping("/roots")
	public Map<String, Object> roots(Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listRoots(c.proto())));
	}

	@GetMapping("/roots/{rootId}/entries")
	public Map<String, Object> rootEntries(@PathVariable String rootId, @RequestParam(required = false) String path,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ListRootEntriesRequest rpc = ListRootEntriesRequest.newBuilder().setCaller(c.proto())
			.setRootId(id(rootId, "project folder")).setPath(param(path, "path", MAX_PATH)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listRootEntries(rpc)));
	}

	@GetMapping("/workspaces")
	public Map<String, Object> workspaces(@RequestParam(required = false) String limit,
			@RequestParam(required = false) String cursor, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		PageRequest rpc = PageRequest.newBuilder().setCaller(c.proto()).setLimit(limit(limit))
			.setCursor(param(cursor, "cursor", 512)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listWorkspaces(rpc)));
	}

	@PostMapping("/workspaces")
	public ResponseEntity<Map<String, Object>> createWorkspace(@RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "kind", "rootId", "path", "name", "clientRequestId");
		String kind = body.required("kind", 20);
		if (!Set.of("standalone", "existing", "new").contains(kind)) {
			throw ApiException.validation(Map.of("kind", "must be standalone, existing or new"));
		}
		String rootId = body.text("rootId", 64);
		CreateWorkspaceRequest rpc = CreateWorkspaceRequest.newBuilder().setCaller(c.proto()).setKind(kind)
			.setRootId(rootId.isEmpty() ? "" : id(rootId, "project folder"))
			.setPath(body.text("path", MAX_PATH)).setName(body.text("name", 80))
			.setClientRequestId(clientId(body.text("clientRequestId", 80), false))
			.build();
		return ResponseEntity.status(HttpStatus.CREATED)
			.body(ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.createWorkspace(rpc))));
	}

	private WorkspaceRequest workspace(Caller c, String workspaceId) {
		return WorkspaceRequest.newBuilder().setCaller(c.proto()).setWorkspaceId(id(workspaceId, "workspace")).build();
	}

	@GetMapping("/workspaces/{workspaceId}")
	public Map<String, Object> getWorkspace(@PathVariable String workspaceId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		WorkspaceRequest rpc = workspace(c, workspaceId);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getWorkspace(rpc)));
	}

	@PostMapping("/workspaces/{workspaceId}/promote")
	public Map<String, Object> promote(@PathVariable String workspaceId, @RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "rootId", "path", "name", "expectedRevision");
		PromoteWorkspaceRequest rpc = PromoteWorkspaceRequest.newBuilder().setCaller(c.proto())
			.setWorkspaceId(id(workspaceId, "workspace"))
			.setRootId(id(body.required("rootId", 64), "project folder"))
			.setPath(body.text("path", MAX_PATH)).setName(body.required("name", 80))
			.setExpectedRevision(body.number("expectedRevision"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.promoteWorkspace(rpc)));
	}

	@PostMapping("/workspaces/{workspaceId}/refresh")
	public Map<String, Object> refresh(@PathVariable String workspaceId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		WorkspaceRequest rpc = workspace(c, workspaceId);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.refreshWorkspace(rpc)));
	}

	@PostMapping("/workspaces/{workspaceId}/close")
	public Map<String, Object> close(@PathVariable String workspaceId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		WorkspaceRequest rpc = workspace(c, workspaceId);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.closeWorkspace(rpc)));
	}

	@GetMapping("/workspaces/{workspaceId}/export")
	public ResponseEntity<byte[]> export(@PathVariable String workspaceId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		WorkspaceRequest rpc = workspace(c, workspaceId);
		ExportResponse exported = coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.exportWorkspace(rpc));
		String filename = exported.getFilename().replaceAll("[^A-Za-z0-9._-]", "-");
		return ResponseEntity.ok()
			.contentType(MediaType.parseMediaType("application/zip"))
			.header(HttpHeaders.CONTENT_DISPOSITION,
					ContentDisposition.attachment().filename(filename.isEmpty() ? "workspace.zip" : filename).build().toString())
			.header("X-Atlas-Export-Files", Integer.toString(exported.getFiles()))
			.body(exported.getData().toByteArray());
	}

	@PutMapping("/workspaces/{workspaceId}/consents/{provider}")
	public Map<String, Object> consent(@PathVariable String workspaceId, @PathVariable String provider,
			@RequestBody(required = false) JsonNode json, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		if (!HOSTED.contains(provider)) {
			throw ApiException.validation(Map.of("provider", "consent applies to anthropic, openai or gemini"));
		}
		CodingBody body = CodingBody.of(json, "granted");
		SetConsentRequest rpc = SetConsentRequest.newBuilder().setCaller(c.proto())
			.setWorkspaceId(id(workspaceId, "workspace")).setProvider(provider).setGranted(body.flag("granted")).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.setConsent(rpc)));
	}

	// ================================================================== files

	@GetMapping("/workspaces/{workspaceId}/tree")
	public Map<String, Object> tree(@PathVariable String workspaceId, @RequestParam(required = false) String path,
			@RequestParam(required = false) String cursor, @RequestParam(required = false) String limit,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		GetTreeRequest rpc = GetTreeRequest.newBuilder().setCaller(c.proto()).setWorkspaceId(id(workspaceId, "workspace"))
			.setPath(param(path, "path", MAX_PATH)).setCursor(param(cursor, "cursor", 512)).setLimit(limit(limit))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getTree(rpc)));
	}

	@GetMapping("/workspaces/{workspaceId}/file")
	public Map<String, Object> file(@PathVariable String workspaceId, @RequestParam String path,
			@RequestParam(required = false) String sessionId, @RequestParam(required = false) String changesetId,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		GetFileRequest rpc = GetFileRequest.newBuilder().setCaller(c.proto()).setWorkspaceId(id(workspaceId, "workspace"))
			.setPath(param(path, "path", MAX_PATH))
			.setSessionId(sessionId == null || sessionId.isEmpty() ? "" : id(sessionId, "coding conversation"))
			.setChangesetId(changesetId == null || changesetId.isEmpty() ? "" : id(changesetId, "changeset"))
			.build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getFile(rpc)));
	}

	@GetMapping("/workspaces/{workspaceId}/search")
	public Map<String, Object> search(@PathVariable String workspaceId, @RequestParam("q") String query,
			@RequestParam(required = false) String limit, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		SearchFilesRequest rpc = SearchFilesRequest.newBuilder().setCaller(c.proto())
			.setWorkspaceId(id(workspaceId, "workspace")).setQuery(param(query, "q", 200)).setLimit(limit(limit)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.searchFiles(rpc)));
	}

	// ================================================================== sessions

	@GetMapping("/sessions")
	public Map<String, Object> sessions(@RequestParam(required = false) String workspaceId,
			@RequestParam(required = false) String limit, @RequestParam(required = false) String cursor,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ListSessionsRequest rpc = ListSessionsRequest.newBuilder().setCaller(c.proto())
			.setWorkspaceId(workspaceId == null || workspaceId.isEmpty() ? "" : id(workspaceId, "workspace"))
			.setLimit(limit(limit)).setCursor(param(cursor, "cursor", 512)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listSessions(rpc)));
	}

	@PostMapping("/sessions")
	public ResponseEntity<Map<String, Object>> createSession(@RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "workspaceId", "title", "clientRequestId");
		CreateSessionRequest rpc = CreateSessionRequest.newBuilder().setCaller(c.proto())
			.setWorkspaceId(id(body.required("workspaceId", 64), "workspace"))
			.setTitle(body.text("title", 120))
			.setClientRequestId(clientId(body.text("clientRequestId", 80), false))
			.build();
		return ResponseEntity.status(HttpStatus.CREATED)
			.body(ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.createSession(rpc))));
	}

	@GetMapping("/sessions/{sessionId}")
	public Map<String, Object> session(@PathVariable String sessionId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		SessionRequest rpc = SessionRequest.newBuilder().setCaller(c.proto())
			.setSessionId(id(sessionId, "coding conversation")).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getSession(rpc)));
	}

	@GetMapping("/sessions/{sessionId}/history")
	public Map<String, Object> history(@PathVariable String sessionId, @RequestParam(required = false) String limit,
			@RequestParam(required = false) String cursor, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ListHistoryRequest rpc = ListHistoryRequest.newBuilder().setCaller(c.proto())
			.setSessionId(id(sessionId, "coding conversation")).setLimit(limit(limit))
			.setCursor(param(cursor, "cursor", 512)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listHistory(rpc)));
	}

	@PostMapping("/sessions/{sessionId}/snapshots")
	public ResponseEntity<Map<String, Object>> snapshot(@PathVariable String sessionId,
			@RequestBody(required = false) JsonNode json, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "label");
		CreateSnapshotRequest rpc = CreateSnapshotRequest.newBuilder().setCaller(c.proto())
			.setSessionId(id(sessionId, "coding conversation")).setLabel(body.text("label", 120)).build();
		return ResponseEntity.status(HttpStatus.CREATED)
			.body(ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.createSnapshot(rpc))));
	}

	// ================================================================== runs

	/** Accepted, not finished: the turn runs in Python; poll the run's events. */
	@PostMapping("/sessions/{sessionId}/turns")
	public ResponseEntity<Map<String, Object>> submit(@PathVariable String sessionId,
			@RequestBody(required = false) JsonNode json, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		CodingBody body = CodingBody.of(json, "clientRequestId", "task", "attachmentRefs",
				"expectedWorkspaceRevision", "expectedProfileVersion");
		SubmitTurnRequest rpc = SubmitTurnRequest.newBuilder().setCaller(c.proto())
			.setSessionId(id(sessionId, "coding conversation"))
			.setClientRequestId(clientId(body.text("clientRequestId", 80), true))
			.setTask(body.required("task", MAX_TASK))
			.addAllAttachmentRefs(body.texts("attachmentRefs", 8, MAX_PATH))
			.setExpectedWorkspaceRevision(body.number("expectedWorkspaceRevision"))
			.setExpectedProfileVersion(body.number("expectedProfileVersion"))
			.build();
		return ResponseEntity.status(HttpStatus.ACCEPTED)
			.body(ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.submitTurn(rpc))));
	}

	@GetMapping("/runs/{runId}")
	public Map<String, Object> run(@PathVariable String runId, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		RunRequest rpc = RunRequest.newBuilder().setCaller(c.proto()).setRunId(id(runId, "run")).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getRun(rpc)));
	}

	@GetMapping("/runs/{runId}/events")
	public Map<String, Object> events(@PathVariable String runId, @RequestParam(required = false) String after,
			@RequestParam(required = false) String limit, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ListRunEventsRequest rpc = ListRunEventsRequest.newBuilder().setCaller(c.proto()).setRunId(id(runId, "run"))
			.setAfterSequence(after(after)).setLimit(limit(limit)).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.listRunEvents(rpc)));
	}

	@PostMapping("/runs/{runId}/cancel")
	public Map<String, Object> cancel(@PathVariable String runId, Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		RunRequest rpc = RunRequest.newBuilder().setCaller(c.proto()).setRunId(id(runId, "run")).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.cancelRun(rpc)));
	}

	// ================================================================== changesets

	@GetMapping("/changesets/{changesetId}")
	public Map<String, Object> changeset(@PathVariable String changesetId, Authentication auth,
			HttpServletRequest request) {
		Caller c = caller(auth, request);
		ChangesetRequest rpc = ChangesetRequest.newBuilder().setCaller(c.proto())
			.setChangesetId(id(changesetId, "changeset")).build();
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.getChangeset(rpc)));
	}

	private ChangesetActionRequest action(Caller c, String changesetId, JsonNode json) {
		CodingBody body = CodingBody.of(json, "revision");
		long revision = body.number("revision");
		if (revision < 1 || revision > Integer.MAX_VALUE) {
			throw ApiException.validation(Map.of("revision", "name the revision you reviewed"));
		}
		return ChangesetActionRequest.newBuilder().setCaller(c.proto()).setChangesetId(id(changesetId, "changeset"))
			.setRevision((int) revision).build();
	}

	@PostMapping("/changesets/{changesetId}/apply")
	public Map<String, Object> apply(@PathVariable String changesetId, @RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ChangesetActionRequest rpc = action(c, changesetId, json);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.applyChangeset(rpc)));
	}

	@PostMapping("/changesets/{changesetId}/discard")
	public Map<String, Object> discard(@PathVariable String changesetId, @RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ChangesetActionRequest rpc = action(c, changesetId, json);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.STANDARD, s -> s.discardChangeset(rpc)));
	}

	@PostMapping("/changesets/{changesetId}/undo")
	public Map<String, Object> undo(@PathVariable String changesetId, @RequestBody(required = false) JsonNode json,
			Authentication auth, HttpServletRequest request) {
		Caller c = caller(auth, request);
		ChangesetActionRequest rpc = action(c, changesetId, json);
		return ProtoMaps.toMap(coding.call(c.requestId(), CodingGrpcClient.SLOW, s -> s.undoChangeset(rpc)));
	}
}
