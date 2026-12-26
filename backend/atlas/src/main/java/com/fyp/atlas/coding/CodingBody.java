package com.fyp.atlas.coding;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.fyp.atlas.exception.ApiException;
import tools.jackson.databind.JsonNode;

/**
 * A request body read field by field against the route's allowlist. Identity is never accepted from the
 * browser: a body naming the caller or a user id is refused, and unknown fields are refused too.
 */
public final class CodingBody {

	static final Set<String> IDENTITY_FIELDS = Set.of("caller", "userId", "user_id", "user", "owner");

	private final JsonNode node;

	private CodingBody(JsonNode node) {
		this.node = node;
	}

	public static CodingBody of(JsonNode node, String... allowed) {
		if (node == null || node.isNull() || node.isMissingNode()) {
			return new CodingBody(null);
		}
		if (!node.isObject()) {
			throw ApiException.validation(Map.of("body", "must be a JSON object"));
		}
		Set<String> permitted = Set.of(allowed);
		Map<String, String> problems = new LinkedHashMap<>();
		for (String name : node.propertyNames()) {
			if (IDENTITY_FIELDS.contains(name)) {
				problems.put(name, "is set by the server from your sign-in and cannot be sent");
			}
			else if (!permitted.contains(name)) {
				problems.put(name, "is not a field of this request");
			}
		}
		if (!problems.isEmpty()) {
			throw ApiException.validation(problems);
		}
		return new CodingBody(node);
	}

	private JsonNode field(String name) {
		if (node == null) {
			return null;
		}
		JsonNode value = node.get(name);
		return value == null || value.isNull() ? null : value;
	}

	public String text(String name, int maxLength) {
		JsonNode value = field(name);
		if (value == null) {
			return "";
		}
		if (!value.isString()) {
			throw ApiException.validation(Map.of(name, "must be a string"));
		}
		String text = value.stringValue();
		if (text.length() > maxLength) {
			throw ApiException.validation(Map.of(name, "must be at most " + maxLength + " characters"));
		}
		return text;
	}

	public String required(String name, int maxLength) {
		String text = text(name, maxLength);
		if (text.isBlank()) {
			throw ApiException.validation(Map.of(name, "is required"));
		}
		return text;
	}

	public boolean flag(String name) {
		JsonNode value = field(name);
		if (value == null) {
			return false;
		}
		if (!value.isBoolean()) {
			throw ApiException.validation(Map.of(name, "must be true or false"));
		}
		return value.booleanValue();
	}

	public long number(String name) {
		JsonNode value = field(name);
		if (value == null) {
			return 0;
		}
		if (!value.isIntegralNumber() || value.longValue() < 0) {
			throw ApiException.validation(Map.of(name, "must be a non-negative whole number"));
		}
		return value.longValue();
	}

	public List<String> texts(String name, int maxItems, int maxLength) {
		JsonNode value = field(name);
		List<String> out = new ArrayList<>();
		if (value == null) {
			return out;
		}
		if (!value.isArray() || value.size() > maxItems) {
			throw ApiException.validation(Map.of(name, "must be a list of at most " + maxItems + " strings"));
		}
		for (JsonNode item : value.values()) {
			if (!item.isString() || item.stringValue().length() > maxLength) {
				throw ApiException.validation(Map.of(name, "must contain strings of at most " + maxLength + " characters"));
			}
			out.add(item.stringValue());
		}
		return out;
	}
}
