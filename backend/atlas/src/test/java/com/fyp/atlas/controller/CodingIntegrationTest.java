package com.fyp.atlas.controller;

import static com.fyp.atlas.support.ApiTestSupport.freshAddress;
import static com.fyp.atlas.support.ApiTestSupport.from;
import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.options;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.List;
import java.util.Map;

import com.fyp.atlas.grpc.v1.PutCredentialRequest;
import com.fyp.atlas.grpc.v1.SubmitTurnRequest;
import com.fyp.atlas.support.ApiTestSupport;
import com.fyp.atlas.support.FakeCodingService;
import com.fyp.atlas.support.FakePipelineConfig;
import com.fyp.atlas.support.PostgresContainer;
import io.grpc.Status;
import tools.jackson.databind.json.JsonMapper;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.system.CapturedOutput;
import org.springframework.boot.test.system.OutputCaptureExtension;
import org.junit.jupiter.api.extension.ExtendWith;
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder;

/** /coding/** through Spring Security, the real gRPC client and an in-process fake of the Python coding layer. */
@SpringBootTest
@AutoConfigureMockMvc
@ExtendWith(OutputCaptureExtension.class)
@Import({ PostgresContainer.class, FakePipelineConfig.class })
class CodingIntegrationTest {

	static final String SESSION = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
	static final String KEY = "sk-test-not-a-real-key-0123456789";

	@Autowired
	MockMvc mvc;

	@Autowired
	JsonMapper json;

	@Autowired
	FakeCodingService fake;

	ApiTestSupport api;
	ApiTestSupport.Account account;

	@BeforeEach
	void setUp() throws Exception {
		api = new ApiTestSupport(mvc, json);
		fake.reset();
		account = api.registerAndLogin();
	}

	private MockHttpServletRequestBuilder authed(MockHttpServletRequestBuilder builder) {
		return from(builder.header("Authorization", "Bearer " + account.token()), freshAddress());
	}

	private MockHttpServletRequestBuilder withJson(MockHttpServletRequestBuilder builder, Object body) {
		return authed(builder.contentType(MediaType.APPLICATION_JSON).content(json.writeValueAsString(body)));
	}

	@Test
	void everyCodingRouteNeedsAToken() throws Exception {
		mvc.perform(from(get("/coding/settings"), freshAddress())).andExpect(status().isUnauthorized());
		mvc.perform(from(post("/coding/sessions/" + SESSION + "/turns"), freshAddress()))
			.andExpect(status().isUnauthorized());
		assertThat(fake.requests).isEmpty();
	}

	@Test
	void theCallerIsAlwaysTheTokenSubject() throws Exception {
		mvc.perform(authed(get("/coding/settings")))
			.andExpect(status().isOk())
			.andExpect(header().string("Cache-Control", "no-store"))
			.andExpect(jsonPath("$.userId").value(account.userId()))
			.andExpect(jsonPath("$.active.version").value(3))
			.andExpect(jsonPath("$.active.version").isNumber());
		assertThat(fake.lastCaller().getUserId()).isEqualTo(account.userId());
		assertThat(fake.lastCaller().getRequestId()).isNotBlank();
	}

	@Test
	void identityInABodyIsRefusedBeforePython() throws Exception {
		for (String field : List.of("caller", "userId", "user_id")) {
			mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"),
					Map.of("clientRequestId", "turn-12345678", "task", "x", field, "someone-else")))
				.andExpect(status().isBadRequest())
				.andExpect(jsonPath("$.code").value("VALIDATION_FAILED"))
				.andExpect(jsonPath("$.details." + field).exists());
		}
		mvc.perform(withJson(put("/coding/settings/active"), Map.of("provider", "scripted", "modelId", "m", "admin", true)))
			.andExpect(status().isBadRequest());
		assertThat(fake.requests).isEmpty();
	}

	@Test
	void submitMapsEveryField() throws Exception {
		mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"),
				Map.of("clientRequestId", "turn-12345678", "task", "Fix the bug", "attachmentRefs", List.of("src/a.py"),
						"expectedWorkspaceRevision", 4, "expectedProfileVersion", 3)))
			.andExpect(status().isAccepted())
			.andExpect(jsonPath("$.status").value("QUEUED"))
			.andExpect(jsonPath("$.profileVersion").value(3));
		SubmitTurnRequest sent = (SubmitTurnRequest) fake.requests.get(0);
		assertThat(sent.getSessionId()).isEqualTo(SESSION);
		assertThat(sent.getTask()).isEqualTo("Fix the bug");
		assertThat(sent.getAttachmentRefsList()).containsExactly("src/a.py");
		assertThat(sent.getExpectedWorkspaceRevision()).isEqualTo(4);
		assertThat(sent.getCaller().getUserId()).isEqualTo(account.userId());
	}

	@Test
	void malformedRequestsAreRejectedInJava() throws Exception {
		mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"), Map.of("task", "x")))
			.andExpect(status().isBadRequest()).andExpect(jsonPath("$.details.clientRequestId").exists());
		mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"),
				Map.of("clientRequestId", "turn-12345678", "task", "x".repeat(20_001))))
			.andExpect(status().isBadRequest());
		mvc.perform(withJson(put("/coding/providers/local/credential"), Map.of("apiKey", KEY)))
			.andExpect(status().isBadRequest());
		mvc.perform(authed(get("/coding/workspaces?limit=abc"))).andExpect(status().isBadRequest());
		mvc.perform(withJson(post("/coding/changesets/" + SESSION + "/apply"), Map.of()))
			.andExpect(status().isBadRequest()).andExpect(jsonPath("$.details.revision").exists());
		assertThat(fake.requests).isEmpty();
	}

	@Test
	void malformedIdsLookExactlyLikeUnknownOnes() throws Exception {
		MvcResult malformed = mvc.perform(authed(get("/coding/workspaces/not-a-uuid")))
			.andExpect(status().isNotFound()).andReturn();
		fake.failWith(Status.NOT_FOUND, "CODING_NOT_FOUND", "No such workspace.", null);
		MvcResult unknown = mvc.perform(authed(get("/coding/workspaces/" + SESSION)))
			.andExpect(status().isNotFound()).andReturn();
		assertThat(api.body(malformed).get("code")).isEqualTo(api.body(unknown).get("code"));
		assertThat(api.body(malformed).get("message")).isEqualTo(api.body(unknown).get("message"));
		assertThat(api.body(unknown).get("code").asString()).isEqualTo("CODING_NOT_FOUND");
	}

	@Test
	void credentialsAreWriteOnly(CapturedOutput output) throws Exception {
		MvcResult result = mvc.perform(withJson(put("/coding/providers/anthropic/credential"),
				Map.of("apiKey", KEY, "sessionOnly", false)))
			.andExpect(status().isOk())
			.andExpect(jsonPath("$.credentialState").value("saved"))
			.andExpect(header().string("Cache-Control", "no-store"))
			.andReturn();
		assertThat(result.getResponse().getContentAsString()).doesNotContain(KEY);
		assertThat(((PutCredentialRequest) fake.requests.get(0)).getApiKey()).isEqualTo(KEY);
		assertThat(output.getAll()).doesNotContain(KEY);
	}

	@Test
	void codingErrorsKeepTheirSpecificCodeAndSafeMessage() throws Exception {
		fake.failWith(Status.FAILED_PRECONDITION, "CONSENT_REQUIRED", "Allow Anthropic to receive context first.", null);
		mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"),
				Map.of("clientRequestId", "turn-12345678", "task", "x")))
			.andExpect(status().is(428))
			.andExpect(jsonPath("$.code").value("CONSENT_REQUIRED"))
			.andExpect(jsonPath("$.message").value("Allow Anthropic to receive context first."));
	}

	@Test
	void aRejectedProviderKeyNeverSignsTheUserOut() throws Exception {
		fake.failWith(Status.FAILED_PRECONDITION, "PROVIDER_AUTH", "The provider rejected the API key.", null);
		mvc.perform(withJson(put("/coding/settings/active"), Map.of("provider", "anthropic", "modelId", "claude-opus-5-5")))
			.andExpect(status().is(424))
			.andExpect(jsonPath("$.code").value("PROVIDER_AUTH"));
		fake.failWith(Status.UNAUTHENTICATED, "PROVIDER_AUTH", "x", null);
		mvc.perform(authed(get("/coding/settings"))).andExpect(status().isServiceUnavailable());
	}

	@Test
	void busyCarriesRetryAfter() throws Exception {
		fake.failWith(Status.RESOURCE_EXHAUSTED, "CODING_BUSY", "A turn is already running.", "5");
		mvc.perform(withJson(post("/coding/sessions/" + SESSION + "/turns"),
				Map.of("clientRequestId", "turn-12345678", "task", "x")))
			.andExpect(status().isTooManyRequests())
			.andExpect(header().string("Retry-After", "5"))
			.andExpect(jsonPath("$.code").value("CODING_BUSY"));
	}

	@Test
	void internalFailuresAreGeneric() throws Exception {
		fake.failWith(Status.INTERNAL, "CODING_INTERNAL", "/home/someone/secret.py exploded", null);
		MvcResult result = mvc.perform(authed(get("/coding/settings"))).andExpect(status().isInternalServerError())
			.andReturn();
		assertThat(result.getResponse().getContentAsString()).doesNotContain("/home");
	}

	@Test
	void unimplementedMeansCodingIsUnavailable() throws Exception {
		mvc.perform(authed(get("/coding/roots")))
			.andExpect(status().isServiceUnavailable())
			.andExpect(jsonPath("$.code").value("CODING_UNAVAILABLE"));
	}

	@Test
	void eventsAndLargeNumbersAreJsonNumbers() throws Exception {
		mvc.perform(authed(get("/coding/runs/" + SESSION + "/events?after=4")))
			.andExpect(status().isOk())
			.andExpect(jsonPath("$.events[0].sequence").value(5))
			.andExpect(jsonPath("$.events[0].paths[0]").value("src/a.py"))
			.andExpect(jsonPath("$.terminal").value(true));
		mvc.perform(authed(get("/coding/workspaces/" + SESSION)))
			.andExpect(jsonPath("$.revision").value(7_000_000_000L))
			.andExpect(jsonPath("$.consents[0]").value("anthropic"))
			.andExpect(jsonPath("$.caller").doesNotExist());
	}

	@Test
	void exportIsAnAttachment() throws Exception {
		MvcResult result = mvc.perform(authed(get("/coding/workspaces/" + SESSION + "/export")))
			.andExpect(status().isOk())
			.andExpect(header().string("Content-Type", "application/zip"))
			.andExpect(header().string("Cache-Control", "no-store"))
			.andReturn();
		assertThat(result.getResponse().getHeader("Content-Disposition")).contains("attachment").contains("my-project-.zip");
		assertThat(result.getResponse().getContentAsByteArray()).startsWith('P', 'K');
	}

	@Test
	void applyAndCreateMapStatuses() throws Exception {
		mvc.perform(withJson(post("/coding/changesets/" + SESSION + "/apply"), Map.of("revision", 2)))
			.andExpect(status().isOk())
			.andExpect(jsonPath("$.state").value("applied"))
			.andExpect(jsonPath("$.revision").value(2))
			.andExpect(jsonPath("$.files[0].additions").value(1));
		mvc.perform(withJson(post("/coding/workspaces"), Map.of("kind", "standalone", "name", "Scratch")))
			.andExpect(status().isCreated())
			.andExpect(jsonPath("$.state").value("virtual"));
		mvc.perform(withJson(post("/coding/workspaces"), Map.of("kind", "everything")))
			.andExpect(status().isBadRequest());
	}

	@Test
	void corsAllowsTheNewMethods() throws Exception {
		mvc.perform(options("/coding/providers/anthropic/credential")
				.header("Origin", "http://localhost:5173")
				.header("Access-Control-Request-Method", "PUT"))
			.andExpect(status().isOk())
			.andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5173"));
		mvc.perform(options("/coding/providers/anthropic/credential")
				.header("Origin", "http://localhost:5173")
				.header("Access-Control-Request-Method", "DELETE"))
			.andExpect(status().isOk());
		mvc.perform(authed(delete("/coding/providers/anthropic/credential")))
			.andExpect(status().isServiceUnavailable());          // the fake does not implement it
	}
}
