package com.fyp.atlas.support;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import com.fyp.atlas.grpc.v1.ActiveProfile;
import com.fyp.atlas.grpc.v1.Changeset;
import com.fyp.atlas.grpc.v1.ChangesetActionRequest;
import com.fyp.atlas.grpc.v1.CodingCaller;
import com.fyp.atlas.grpc.v1.CodingServiceGrpc;
import com.fyp.atlas.grpc.v1.CodingSettings;
import com.fyp.atlas.grpc.v1.CreateWorkspaceRequest;
import com.fyp.atlas.grpc.v1.CredentialStatus;
import com.fyp.atlas.grpc.v1.ExportResponse;
import com.fyp.atlas.grpc.v1.FileChange;
import com.fyp.atlas.grpc.v1.ListRunEventsRequest;
import com.fyp.atlas.grpc.v1.ListRunEventsResponse;
import com.fyp.atlas.grpc.v1.PutCredentialRequest;
import com.fyp.atlas.grpc.v1.RunEvent;
import com.fyp.atlas.grpc.v1.RunStatus;
import com.fyp.atlas.grpc.v1.SetActiveProfileRequest;
import com.fyp.atlas.grpc.v1.SubmitTurnRequest;
import com.fyp.atlas.grpc.v1.Workspace;
import com.fyp.atlas.grpc.v1.WorkspaceRequest;
import com.google.protobuf.ByteString;
import com.google.protobuf.Message;
import io.grpc.Metadata;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;

/**
 * The Python CodingService as the Java tests see it: records every request (so tests can check the caller came
 * from the JWT), answers a few RPCs with canned messages, and can fail with a status and coding trailers.
 * RPCs it does not override answer UNIMPLEMENTED, like a Python server without coding.
 */
public class FakeCodingService extends CodingServiceGrpc.CodingServiceImplBase {

	static final Metadata.Key<String> CODE = Metadata.Key.of("atlas-error-code", Metadata.ASCII_STRING_MARSHALLER);
	static final Metadata.Key<String> SAFE = Metadata.Key.of("atlas-safe-message", Metadata.ASCII_STRING_MARSHALLER);
	static final Metadata.Key<String> RETRY = Metadata.Key.of("atlas-retry-after", Metadata.ASCII_STRING_MARSHALLER);

	public final List<Message> requests = new CopyOnWriteArrayList<>();
	private volatile Status failStatus;
	private volatile String failCode;
	private volatile String failMessage;
	private volatile String failRetry;

	public void reset() {
		requests.clear();
		failStatus = null;
		failCode = null;
		failMessage = null;
		failRetry = null;
	}

	public void failWith(Status status, String code, String message, String retryAfter) {
		failStatus = status;
		failCode = code;
		failMessage = message;
		failRetry = retryAfter;
	}

	public CodingCaller lastCaller() {
		Message last = requests.get(requests.size() - 1);
		if (last instanceof CodingCaller caller) {
			return caller;
		}
		return (CodingCaller) last.getField(last.getDescriptorForType().findFieldByName("caller"));
	}

	private <T> boolean failed(Message request, StreamObserver<T> observer) {
		requests.add(request);
		if (failStatus == null) {
			return false;
		}
		Metadata trailers = new Metadata();
		if (failCode != null) {
			trailers.put(CODE, failCode);
		}
		if (failMessage != null) {
			trailers.put(SAFE, failMessage);
		}
		if (failRetry != null) {
			trailers.put(RETRY, failRetry);
		}
		observer.onError(failStatus.withDescription(failMessage == null ? "python detail /srv/x.py" : failMessage)
			.asRuntimeException(trailers));
		return true;
	}

	private static <T> void reply(StreamObserver<T> observer, T value) {
		observer.onNext(value);
		observer.onCompleted();
	}

	@Override
	public void getSettings(CodingCaller request, StreamObserver<CodingSettings> observer) {
		if (!failed(request, observer)) {
			reply(observer, CodingSettings.newBuilder().setUserId(request.getUserId()).setSecureStorage(true)
				.setActive(ActiveProfile.newBuilder().setProvider("scripted").setModelId("scripted-v1").setVersion(3)
					.setReady(true))
				.build());
		}
	}

	@Override
	public void setActiveProfile(SetActiveProfileRequest request, StreamObserver<CodingSettings> observer) {
		if (!failed(request, observer)) {
			reply(observer, CodingSettings.newBuilder().setActive(ActiveProfile.newBuilder()
				.setProvider(request.getProvider()).setModelId(request.getModelId()).setVersion(4)).build());
		}
	}

	@Override
	public void putCredential(PutCredentialRequest request, StreamObserver<CredentialStatus> observer) {
		if (!failed(request, observer)) {
			reply(observer, CredentialStatus.newBuilder().setProvider(request.getProvider())
				.setCredentialState(request.getSessionOnly() ? "session" : "saved").build());
		}
	}

	@Override
	public void createWorkspace(CreateWorkspaceRequest request, StreamObserver<Workspace> observer) {
		if (!failed(request, observer)) {
			reply(observer, Workspace.newBuilder().setWorkspaceId("11111111-2222-4333-8444-555555555555")
				.setKind(request.getKind()).setState("virtual").setDisplayName(request.getName()).setRevision(0)
				.build());
		}
	}

	@Override
	public void getWorkspace(WorkspaceRequest request, StreamObserver<Workspace> observer) {
		if (!failed(request, observer)) {
			reply(observer, Workspace.newBuilder().setWorkspaceId(request.getWorkspaceId()).setRevision(7_000_000_000L)
				.addConsents("anthropic").build());
		}
	}

	@Override
	public void exportWorkspace(WorkspaceRequest request, StreamObserver<ExportResponse> observer) {
		if (!failed(request, observer)) {
			reply(observer, ExportResponse.newBuilder().setFilename("my project?.zip")
				.setData(ByteString.copyFrom(new byte[] { 'P', 'K', 3, 4 })).setFiles(2).build());
		}
	}

	@Override
	public void submitTurn(SubmitTurnRequest request, StreamObserver<RunStatus> observer) {
		if (!failed(request, observer)) {
			reply(observer, RunStatus.newBuilder().setRunId("99999999-2222-4333-8444-555555555555")
				.setSessionId(request.getSessionId()).setStatus("QUEUED").setProfileVersion(3).build());
		}
	}

	@Override
	public void listRunEvents(ListRunEventsRequest request, StreamObserver<ListRunEventsResponse> observer) {
		if (!failed(request, observer)) {
			reply(observer, ListRunEventsResponse.newBuilder()
				.addEvents(RunEvent.newBuilder().setSequence(request.getAfterSequence() + 1).setType("final")
					.setStatus("COMPLETED").setTerminal(true).addPaths("src/a.py"))
				.setRun(RunStatus.newBuilder().setRunId(request.getRunId()).setStatus("COMPLETED"))
				.setTerminal(true).build());
		}
	}

	@Override
	public void applyChangeset(ChangesetActionRequest request, StreamObserver<Changeset> observer) {
		if (!failed(request, observer)) {
			reply(observer, Changeset.newBuilder().setChangesetId(request.getChangesetId())
				.setRevision(request.getRevision()).setState("applied").setCanUndo(true)
				.addFiles(FileChange.newBuilder().setPath("src/a.py").setOperation("modify").setAdditions(1)
					.setDiff("--- a/src/a.py\n+++ b/src/a.py\n"))
				.build());
		}
	}
}
