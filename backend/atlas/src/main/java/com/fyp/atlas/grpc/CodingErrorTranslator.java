package com.fyp.atlas.grpc;

import java.time.Duration;
import java.util.Map;
import java.util.regex.Pattern;

import com.fyp.atlas.exception.ApiException;
import com.fyp.atlas.exception.CodingApiException;
import com.fyp.atlas.exception.ErrorCode;
import io.grpc.Metadata;
import io.grpc.Status;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;

/**
 * A CodingService failure as the REST error the browser sees. The coding layer writes its messages for the end
 * user and sends them in the atlas-safe-message trailer; that text is passed on (bounded, control characters
 * removed) only together with a recognised error code. Anything else gets a generic message. A provider
 * rejecting a key is never a 401: that would sign the user out of Atlas.
 */
public final class CodingErrorTranslator {

	private static final Logger log = LoggerFactory.getLogger(CodingErrorTranslator.class);

	static final Metadata.Key<String> SAFE_MESSAGE = Metadata.Key.of("atlas-safe-message",
			Metadata.ASCII_STRING_MARSHALLER);
	static final Metadata.Key<String> RETRY_AFTER = Metadata.Key.of("atlas-retry-after",
			Metadata.ASCII_STRING_MARSHALLER);
	private static final Pattern CODE = Pattern.compile("[A-Z][A-Z_]{2,40}");

	/** Python's error code -> the HTTP status it becomes. Unlisted codes fall back to the gRPC status. */
	static final Map<String, HttpStatus> STATUS_BY_CODE = Map.ofEntries(
			Map.entry("CODING_NOT_FOUND", HttpStatus.NOT_FOUND),
			Map.entry("CODING_INVALID", HttpStatus.BAD_REQUEST),
			Map.entry("PATH_REJECTED", HttpStatus.BAD_REQUEST),
			Map.entry("PATH_EXCLUDED", HttpStatus.FORBIDDEN),
			Map.entry("INVALID_CURSOR", HttpStatus.BAD_REQUEST),
			Map.entry("IDEMPOTENCY_MISMATCH", HttpStatus.CONFLICT),
			Map.entry("CODING_CONFLICT", HttpStatus.CONFLICT),
			Map.entry("CODING_STALE", HttpStatus.CONFLICT),
			Map.entry("PROFILE_CHANGED", HttpStatus.CONFLICT),
			Map.entry("WORKSPACE_CHANGED", HttpStatus.CONFLICT),
			Map.entry("WORKSPACE_CLOSED", HttpStatus.CONFLICT),
			Map.entry("ROOT_UNAVAILABLE", HttpStatus.CONFLICT),
			Map.entry("CODING_BUSY", HttpStatus.TOO_MANY_REQUESTS),
			Map.entry("CODING_SETUP_REQUIRED", HttpStatus.PRECONDITION_REQUIRED),
			Map.entry("CREDENTIAL_REQUIRED", HttpStatus.PRECONDITION_REQUIRED),
			Map.entry("MODEL_NOT_INSTALLED", HttpStatus.PRECONDITION_REQUIRED),
			Map.entry("PROVIDER_DISABLED", HttpStatus.PRECONDITION_REQUIRED),
			Map.entry("CONSENT_REQUIRED", HttpStatus.PRECONDITION_REQUIRED),
			Map.entry("INSUFFICIENT_STORAGE", HttpStatus.INSUFFICIENT_STORAGE),
			Map.entry("PAYLOAD_TOO_LARGE", HttpStatus.CONTENT_TOO_LARGE),
			Map.entry("CONTEXT_TOO_LARGE", HttpStatus.UNPROCESSABLE_CONTENT),
			Map.entry("MODEL_UNAVAILABLE", HttpStatus.SERVICE_UNAVAILABLE),
			Map.entry("PROVIDER_AUTH", HttpStatus.FAILED_DEPENDENCY),
			Map.entry("PROVIDER_ENTITLEMENT", HttpStatus.FAILED_DEPENDENCY),
			Map.entry("PROVIDER_MODEL", HttpStatus.FAILED_DEPENDENCY),
			Map.entry("PROVIDER_RATE_LIMIT", HttpStatus.TOO_MANY_REQUESTS),
			Map.entry("PROVIDER_OVERLOADED", HttpStatus.SERVICE_UNAVAILABLE),
			Map.entry("PROVIDER_TIMEOUT", HttpStatus.GATEWAY_TIMEOUT),
			Map.entry("PROVIDER_NETWORK", HttpStatus.BAD_GATEWAY),
			Map.entry("PROVIDER_ERROR", HttpStatus.BAD_GATEWAY),
			Map.entry("PROVIDER_REFUSED", HttpStatus.UNPROCESSABLE_CONTENT));

	private CodingErrorTranslator() {
	}

	public static ApiException translate(Throwable failure) {
		Status status = Status.fromThrowable(failure);
		Metadata trailers = Status.trailersFromThrowable(failure);
		String code = trailers == null ? null : trailers.get(GrpcErrorTranslator.ERROR_CODE);
		String message = trailers == null ? null : trailers.get(SAFE_MESSAGE);
		Duration retry = retryAfter(trailers);
		switch (status.getCode()) {
			case NOT_FOUND, INVALID_ARGUMENT, FAILED_PRECONDITION, ABORTED, ALREADY_EXISTS, OUT_OF_RANGE ->
				log.debug("Coding call refused: {} {}", status.getCode(), code == null ? "" : code);
			default -> log.warn("Coding call failed: {} {}", status.getCode(), code == null ? "" : code);
		}
		switch (status.getCode()) {
			case UNIMPLEMENTED:
				return new ApiException(ErrorCode.CODING_UNAVAILABLE);
			case UNAUTHENTICATED:
			case PERMISSION_DENIED:
				log.error("The Python coding service refused this service's credentials or caller identity");
				return new ApiException(ErrorCode.BACKEND_UNAVAILABLE, ErrorCode.BACKEND_UNAVAILABLE.defaultMessage(),
						null, null, failure);
			case INTERNAL:
			case UNKNOWN:
			case DATA_LOSS:
				return new ApiException(ErrorCode.INTERNAL_ERROR, "Coding failed unexpectedly.", null, null, failure);
			default:
				break;
		}
		if (code == null || !CODE.matcher(code).matches()) {
			// No coding code: the channel or the server failed before the coding layer answered.
			return switch (status.getCode()) {
				case DEADLINE_EXCEEDED -> new ApiException(ErrorCode.BACKEND_TIMEOUT);
				case RESOURCE_EXHAUSTED -> new ApiException(ErrorCode.BACKEND_BUSY,
						ErrorCode.BACKEND_BUSY.defaultMessage(), null, Duration.ofSeconds(10), failure);
				default -> new ApiException(ErrorCode.BACKEND_UNAVAILABLE, ErrorCode.BACKEND_UNAVAILABLE.defaultMessage(),
						null, null, failure);
			};
		}
		HttpStatus http = STATUS_BY_CODE.getOrDefault(code, fromGrpc(status.getCode()));
		if (http == HttpStatus.UNAUTHORIZED) {
			http = HttpStatus.FAILED_DEPENDENCY;
		}
		return new CodingApiException(http, code, clean(message, http), retry, failure);
	}

	static HttpStatus fromGrpc(Status.Code code) {
		return switch (code) {
			case NOT_FOUND -> HttpStatus.NOT_FOUND;
			case INVALID_ARGUMENT, OUT_OF_RANGE -> HttpStatus.BAD_REQUEST;
			case ALREADY_EXISTS, ABORTED, FAILED_PRECONDITION -> HttpStatus.CONFLICT;
			case RESOURCE_EXHAUSTED -> HttpStatus.TOO_MANY_REQUESTS;
			case DEADLINE_EXCEEDED -> HttpStatus.GATEWAY_TIMEOUT;
			case UNAVAILABLE, CANCELLED -> HttpStatus.SERVICE_UNAVAILABLE;
			default -> HttpStatus.INTERNAL_SERVER_ERROR;
		};
	}

	private static Duration retryAfter(Metadata trailers) {
		if (trailers == null) {
			return null;
		}
		String raw = trailers.get(RETRY_AFTER);
		try {
			long seconds = raw == null ? 0 : Long.parseLong(raw);
			return seconds > 0 ? Duration.ofSeconds(Math.min(seconds, 3600)) : null;
		}
		catch (NumberFormatException error) {
			return null;
		}
	}

	static String clean(String message, HttpStatus status) {
		if (message == null || message.isBlank()) {
			return status.getReasonPhrase();
		}
		String text = message.replaceAll("\\p{Cntrl}", " ").strip();
		return text.length() > 500 ? text.substring(0, 500) : text;
	}
}
