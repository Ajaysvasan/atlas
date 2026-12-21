package com.fyp.atlas.coding;

import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.google.protobuf.ByteString;
import com.google.protobuf.Descriptors.EnumValueDescriptor;
import com.google.protobuf.Descriptors.FieldDescriptor;
import com.google.protobuf.MessageOrBuilder;

/**
 * A coding response message as JSON-ready maps: lowerCamel field names, every field present (defaults
 * included), 64-bit integers as JSON numbers (every coding value fits in 2^53), bytes as base64.
 */
public final class ProtoMaps {

	private ProtoMaps() {
	}

	public static Map<String, Object> toMap(MessageOrBuilder message) {
		Map<String, Object> out = new LinkedHashMap<>();
		for (FieldDescriptor field : message.getDescriptorForType().getFields()) {
			if (field.getName().equals("caller")) {
				continue;
			}
			out.put(field.getJsonName(), value(field, message.getField(field)));
		}
		return out;
	}

	private static Object value(FieldDescriptor field, Object raw) {
		if (field.isRepeated()) {
			List<Object> items = new ArrayList<>();
			for (Object item : (List<?>) raw) {
				items.add(single(field, item));
			}
			return items;
		}
		return single(field, raw);
	}

	private static Object single(FieldDescriptor field, Object raw) {
		return switch (field.getJavaType()) {
			case MESSAGE -> toMap((MessageOrBuilder) raw);
			case ENUM -> ((EnumValueDescriptor) raw).getName();
			case BYTE_STRING -> Base64.getEncoder().encodeToString(((ByteString) raw).toByteArray());
			default -> raw;
		};
	}
}
