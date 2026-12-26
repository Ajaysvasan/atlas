package com.fyp.atlas.grpc;

import static org.assertj.core.api.Assertions.assertThat;

import com.fyp.atlas.exception.ApiException;
import com.fyp.atlas.exception.CodingApiException;
import com.fyp.atlas.exception.ErrorCode;
import io.grpc.Metadata;
import io.grpc.Status;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;

class CodingErrorTranslatorTest {

	private static ApiException failure(Status status, String code, String message) {
		Metadata trailers = new Metadata();
		if (code != null) {
			trailers.put(GrpcErrorTranslator.ERROR_CODE, code);
		}
		if (message != null) {
			trailers.put(CodingErrorTranslator.SAFE_MESSAGE, message);
		}
		return CodingErrorTranslator.translate(status.asRuntimeException(trailers));
	}

	@Test
	void noCodingCodeEverBecomesUnauthorizedOrForbiddenForAuth() {
		CodingErrorTranslator.STATUS_BY_CODE.forEach((code, status) -> assertThat(status)
			.as(code).isNotIn(HttpStatus.UNAUTHORIZED));
		assertThat(CodingErrorTranslator.STATUS_BY_CODE.get("PROVIDER_AUTH")).isEqualTo(HttpStatus.FAILED_DEPENDENCY);
	}

	@Test
	void unknownCodesFallBackToTheGrpcStatus() {
		ApiException error = failure(Status.ABORTED, "SOMETHING_NEW", "Try again.");
		assertThat(error).isInstanceOf(CodingApiException.class);
		assertThat(((CodingApiException) error).httpStatus()).isEqualTo(HttpStatus.CONFLICT);
		assertThat(error.getMessage()).isEqualTo("Try again.");
	}

	@Test
	void anOverloadedProviderIsServiceUnavailableWithRetryAfter() {
		Metadata trailers = new Metadata();
		trailers.put(GrpcErrorTranslator.ERROR_CODE, "PROVIDER_OVERLOADED");
		trailers.put(CodingErrorTranslator.SAFE_MESSAGE, "The provider is overloaded right now.");
		trailers.put(CodingErrorTranslator.RETRY_AFTER, "30");
		ApiException error = CodingErrorTranslator.translate(Status.UNAVAILABLE.asRuntimeException(trailers));
		assertThat(((CodingApiException) error).httpStatus()).isEqualTo(HttpStatus.SERVICE_UNAVAILABLE);
		assertThat(error.retryAfter()).hasSeconds(30);
	}

	@Test
	void messagesAreBoundedAndControlCharactersRemoved() {
		ApiException error = failure(Status.INVALID_ARGUMENT, "CODING_INVALID", "bad\u0007 input " + "x".repeat(900));
		assertThat(error.getMessage()).doesNotContain("\u0007").hasSizeLessThanOrEqualTo(500);
	}

	@Test
	void withoutACodeTheChannelIsBlamed() {
		assertThat(failure(Status.UNAVAILABLE, null, null).code()).isEqualTo(ErrorCode.BACKEND_UNAVAILABLE);
		assertThat(failure(Status.DEADLINE_EXCEEDED, null, null).code()).isEqualTo(ErrorCode.BACKEND_TIMEOUT);
		assertThat(failure(Status.UNIMPLEMENTED, null, null).code()).isEqualTo(ErrorCode.CODING_UNAVAILABLE);
		assertThat(failure(Status.INTERNAL, "CODING_INTERNAL", "/srv/secret").getMessage())
			.isEqualTo("Coding failed unexpectedly.");
	}
}
