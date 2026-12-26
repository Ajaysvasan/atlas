package com.fyp.atlas.exception;

import java.time.Duration;

import org.springframework.http.HttpStatus;

/**
 * A coding-layer failure: the HTTP status and the specific, stable code Python reported (for example
 * CONSENT_REQUIRED or PROVIDER_AUTH), with the safe message Python wrote for the user.
 */
public class CodingApiException extends ApiException {

	private final HttpStatus httpStatus;
	private final String publicCode;

	public CodingApiException(HttpStatus httpStatus, String publicCode, String message, Duration retryAfter,
			Throwable cause) {
		super(ErrorCode.INTERNAL_ERROR, message, null, retryAfter, cause);
		this.httpStatus = httpStatus;
		this.publicCode = publicCode;
	}

	public HttpStatus httpStatus() {
		return httpStatus;
	}

	public String publicCode() {
		return publicCode;
	}
}
