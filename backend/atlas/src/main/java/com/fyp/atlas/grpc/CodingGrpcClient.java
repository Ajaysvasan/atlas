package com.fyp.atlas.grpc;

import java.time.Duration;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;

import com.fyp.atlas.config.AtlasProperties;
import com.fyp.atlas.grpc.v1.CodingServiceGrpc;
import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.StatusRuntimeException;
import io.grpc.stub.MetadataUtils;

import org.springframework.stereotype.Component;

/**
 * Calls to the Python coding layer over the same authenticated channel as the pipeline. Every call carries the
 * service token and the request id and has a deadline; none is retried (submissions are deduplicated by their
 * client request id instead). Long work never holds a call: turns and downloads run asynchronously in Python.
 */
@Component
public class CodingGrpcClient {

	/** Reads, writes that touch only Atlas state, and starting async work. */
	public static final Duration STANDARD = Duration.ofSeconds(20);

	/** Calls that wait on a provider's metadata endpoint, a promotion copy or an export. */
	public static final Duration SLOW = Duration.ofSeconds(90);

	private final AtlasProperties.Grpc settings;
	private final CodingServiceGrpc.CodingServiceBlockingStub blocking;

	public CodingGrpcClient(ManagedChannel atlasChannel, AtlasProperties properties) {
		this.settings = properties.grpc();
		this.blocking = CodingServiceGrpc.newBlockingStub(atlasChannel);
	}

	public <T> T call(String requestId, Duration deadline, Function<CodingServiceGrpc.CodingServiceBlockingStub, T> rpc) {
		Metadata headers = new Metadata();
		headers.put(AtlasGrpcClient.AUTHORIZATION, "Bearer " + settings.serviceToken());
		headers.put(AtlasGrpcClient.REQUEST_ID, requestId);
		try {
			return rpc.apply(blocking.withInterceptors(MetadataUtils.newAttachHeadersInterceptor(headers))
				.withDeadlineAfter(deadline.toMillis(), TimeUnit.MILLISECONDS));
		}
		catch (StatusRuntimeException failure) {
			throw CodingErrorTranslator.translate(failure);
		}
	}
}
