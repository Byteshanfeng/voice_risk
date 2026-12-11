#pragma once

// Private declarations shared by the rule-engine translation units.
#include "rule_engine.h"
#include "aho_corasick.h"
#include <optional>
#include <string>
#include <vector>

namespace vr::rule_engine_internal {

// common
std::string toLowerAsciiSafe(const std::string& s);
bool hasWholeWordIn(const std::string& text, const std::string& kw);
std::string withoutPolicePleaseTypo(const std::string& text);
bool keywordMatchesTextView(const std::string& lowerText, const std::string& kw,
                            bool applyNegationWindow);
std::vector<std::string> extractFilteredHits(const AhoCorasick& ac, const std::string& normalizedInput,
                                             const std::string& rawInput,
                                             bool applyNegationWindow = false);
extern const std::vector<std::string> kMediumContextual;
extern const std::vector<std::string> kMediumPressureQualifiers;
extern const std::vector<std::string> kVagueDeadlines;
extern const AhoCorasick kAcPositiveWillingness;
extern const AhoCorasick kAcNegativeWillingness;
extern const AhoCorasick kAcThirdParty;
extern const AhoCorasick thirdPartyReplies;
extern const AhoCorasick kAcVoicemail;
extern const AhoCorasick kAcEmptyNumber;
extern const AhoCorasick kAcDistress;
extern const AhoCorasick kAcHighRisk;
extern const AhoCorasick kAcMediumRisk;
extern const AhoCorasick kAcConnectionIssue;
extern const AhoCorasick kAcContactBizResponse;
extern const AhoCorasick kAcScriptLeak;
extern const AhoCorasick kAcFullBalance;
extern const AhoCorasick kAcA01Threat;
extern const AhoCorasick kAcA02Profanity;
extern const AhoCorasick kAcA03ThirdPartyDisc;
extern const AhoCorasick kAcA04FakeLegal;
extern const AhoCorasick kAcA09UnauthorizedFees;
extern const AhoCorasick kAcA12Discriminatory;
std::vector<const Segment*> filterCustomer(const std::vector<Segment>& segs);
std::string joinNormalized(const std::vector<const Segment*>& segs);
std::string joinRaw(const std::vector<const Segment*>& segs);
std::vector<std::string> collectEvidence(const std::vector<const Segment*>& segs,
                                         const std::vector<std::string>& keywords, int limit = 3);
bool isLikelyAgentScriptLeak(const std::string& text);
bool isShortAffirmativeEvidence(const std::string& text);
int wordCount(const std::string& text);
bool isSubstantiveCustomerTurn(const Segment& turn);

// contact
bool isContactHardBlocked(const std::vector<Segment>& segments);
bool isIdentityCheck(const Segment& turn);
bool hasThirdPartyRelay(const Segment& turn);
const AhoCorasick& automatedPaymentBroadcastCues();
bool isAutomatedNoHumanBroadcast(const std::vector<Segment>& segments, const ContactLabel& contact);

// ptp
bool hasSpecificDeadline(const std::optional<std::string>& d);
bool isWillingnessEligibleCustomerSegment(const Segment& seg);
bool asksForPayment(const std::string& text);

} // namespace vr::rule_engine_internal
