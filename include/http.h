#pragma once
#include "store.h"
#include <functional>

namespace httplib {
class Server;
}

namespace vr {
using CallsQuery = std::function<Json(const std::string &caller, const std::string &callee,
                                      const std::string &call, unsigned limit, unsigned offset)>;

void configureHttp(httplib::Server &server, CallsQuery queryCalls);
void serveHttp();
} // namespace vr
