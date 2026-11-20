//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for getifaddrs and freeifaddrs.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/sys_resource_macros.h"
#include "hdr/sys_socket_macros.h"
#include "hdr/types/sa_family_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/struct_ifaddrs.h"
#include "hdr/types/struct_in6_addr.h"
#include "hdr/types/struct_in_addr.h"
#include "hdr/types/struct_rlimit.h"
#include "hdr/types/struct_sockaddr.h"
#include "hdr/types/struct_sockaddr_in.h"
#include "hdr/types/struct_sockaddr_in6.h"
#include "src/__support/CPP/array.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/CPP/span.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/tuple.h"
#include "src/__support/error_or.h"
#include "src/__support/net/address.h"
#include "src/__support/net/linux/netlink.h"
#include "src/ifaddrs/freeifaddrs.h"
#include "src/ifaddrs/getifaddrs.h"
#include "src/ifaddrs/linux/getifaddrs_impl.h"
#include "src/string/memory_utils/inline_memcpy.h"
#include "src/sys/resource/getrlimit.h"
#include "src/sys/resource/setrlimit.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/__support/net/linux/netlink_test_support.h"

#include <linux/if_addr.h>
#include <linux/if_link.h>
#include <linux/if_packet.h>
#include <linux/netdevice.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>

using namespace LIBC_NAMESPACE::testing::ErrnoSetterMatcher;
using LIBC_NAMESPACE::Error;
using LIBC_NAMESPACE::cpp::array;
using LIBC_NAMESPACE::cpp::get;
using LIBC_NAMESPACE::cpp::span;
using LIBC_NAMESPACE::cpp::string_view;
using LIBC_NAMESPACE::net::MAX_DUMP_ATTEMPTS;
using LIBC_NAMESPACE::net::detail::SockAddrLL;
using LIBC_NAMESPACE::testing::AttrBytes;
using LIBC_NAMESPACE::testing::AttrString;
using LIBC_NAMESPACE::testing::build_generic_nlmsg_packet;
using LIBC_NAMESPACE::testing::build_nlmsg_done_packet;
using LIBC_NAMESPACE::testing::build_nlmsg_packet;
using LIBC_NAMESPACE::testing::FakeNetworkSyscallPolicy;
using LIBC_NAMESPACE::testing::FakeNetworkSyscallPolicyData;
using LIBC_NAMESPACE::testing::mark_interrupted;

namespace {

// Hardware types (ARPHRD_*) and interface flags (IFF_*). We just check that
// these get passed through, so their meaning is not important.
constexpr unsigned short HW_TYPE_ETHER = 1;
constexpr unsigned short HW_TYPE_INFINIBAND = 32;
constexpr unsigned short HW_TYPE_LOOPBACK = 772;
constexpr unsigned short HW_TYPE_NONE = 65534;
constexpr unsigned int FLAGS_ETH = 0x11043;
constexpr unsigned int FLAGS_LO = 0x10049;
constexpr unsigned int FLAGS_WG = 0x91;

using AttrName = AttrString<IFLA_IFNAME>;
using AttrAddress = AttrBytes<IFLA_ADDRESS>;
using AttrBroadcast = AttrBytes<IFLA_BROADCAST>;
using AttrIfaAddress = AttrBytes<IFA_ADDRESS>;
using AttrIfaLocal = AttrBytes<IFA_LOCAL>;
using AttrIfaBroadcast = AttrBytes<IFA_BROADCAST>;
using AttrIfaLabel = AttrString<IFA_LABEL>;

constexpr uint8_t ETH0_ADDR[] = {0x02, 0x42, 0xac, 0x11, 0x00, 0x02};
constexpr uint8_t ETH_BROADCAST[] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
constexpr uint8_t LO_ADDR[] = {0, 0, 0, 0, 0, 0};

// The requests we expect to see if both dumps run to completion.
constexpr uint16_t LINK_ONLY[] = {RTM_GETLINK};
constexpr uint16_t LINK_AND_ADDR[] = {RTM_GETLINK, RTM_GETADDR};

array<uint8_t, 4> ipv4(const char *str) {
  struct in_addr addr;
  if (!LIBC_NAMESPACE::net::str_to_ipv4(str, addr))
    __builtin_trap();
  array<uint8_t, 4> result;
  LIBC_NAMESPACE::inline_memcpy(result.data(), &addr, sizeof(addr));
  return result;
}

array<uint8_t, 16> ipv6(const char *str) {
  struct in6_addr addr;
  if (!LIBC_NAMESPACE::net::str_to_ipv6(str, addr))
    __builtin_trap();
  array<uint8_t, 16> result;
  LIBC_NAMESPACE::inline_memcpy(result.data(), &addr, sizeof(addr));
  return result;
}

template <typename... Attrs>
size_t build_link_packet(uint8_t *buf, int index, unsigned int flags,
                         unsigned short type, const Attrs &...attrs) {
  struct ifinfomsg ifm = {};
  ifm.ifi_family = AF_UNSPEC;
  ifm.ifi_type = type;
  ifm.ifi_index = index;
  ifm.ifi_flags = flags;
  return build_nlmsg_packet(buf, RTM_NEWLINK, ifm, attrs...);
}

template <typename... Attrs>
size_t build_addr_packet(uint8_t *buf, unsigned char family,
                         unsigned char prefixlen, unsigned int index,
                         const Attrs &...attrs) {
  struct ifaddrmsg ifam = {};
  ifam.ifa_family = family;
  ifam.ifa_prefixlen = prefixlen;
  ifam.ifa_index = index;
  return build_nlmsg_packet(buf, RTM_NEWADDR, ifam, attrs...);
}

string_view as_string_view(span<const uint8_t> bytes) {
  return string_view(reinterpret_cast<const char *>(bytes.data()),
                     bytes.size());
}

/// Returns the hardware address stored in an AF_PACKET address.
string_view get_link_address(const struct sockaddr *addr) {
  auto *ll = reinterpret_cast<const SockAddrLL *>(addr);
  return string_view(reinterpret_cast<const char *>(ll->sll_addr),
                     ll->sll_halen);
}

uint32_t get_scope_id(const struct sockaddr *addr) {
  return reinterpret_cast<const struct sockaddr_in6 *>(addr)->sin6_scope_id;
}

struct LlvmLibcGetIfAddrsTest
    : public LIBC_NAMESPACE::testing::ErrnoCheckingTest {
  static constexpr int FAKE_SOCKET = 47;
  static FakeNetworkSyscallPolicyData policy_data;
  using Policy = FakeNetworkSyscallPolicy<&policy_data>;

  void SetUp() override {
    ErrnoCheckingTest::SetUp();
    policy_data = {};
  }
};

struct LlvmLibcGetIfAddrsSocketTest : public LlvmLibcGetIfAddrsTest {
  alignas(struct nlmsghdr) uint8_t done_buf[64];
  size_t done_len;
  alignas(struct nlmsghdr) uint8_t links_buf[1024];
  size_t links_len;

  void SetUp() override {
    LlvmLibcGetIfAddrsTest::SetUp();
    policy_data.socket_results.push_back(FAKE_SOCKET);

    done_len = build_nlmsg_done_packet(done_buf);
    links_len = build_link_packet(links_buf, 1, FLAGS_LO, HW_TYPE_LOOPBACK,
                                  AttrName{"lo"});
    links_len += build_link_packet(links_buf + links_len, 2, FLAGS_ETH,
                                   HW_TYPE_ETHER, AttrName{"eth0"});
    links_len += build_nlmsg_done_packet(links_buf + links_len);
  }

  void TearDown() override {
    ASSERT_EQ(policy_data.socket_calls.size(), size_t(1));
    ASSERT_EQ(get<0>(policy_data.socket_calls[0]), AF_NETLINK);
    ASSERT_EQ(get<1>(policy_data.socket_calls[0]), SOCK_RAW | SOCK_CLOEXEC);
    ASSERT_EQ(get<2>(policy_data.socket_calls[0]), NETLINK_ROUTE);

    ASSERT_EQ(policy_data.close_calls.size(), size_t(1));
    ASSERT_EQ(policy_data.close_calls[0], FAKE_SOCKET);
    ASSERT_TRUE(policy_data.sendto_results.empty());
    ASSERT_TRUE(policy_data.recv_results.empty());
    LlvmLibcGetIfAddrsTest::TearDown();
  }

  void push_recv(const uint8_t *buf, size_t len) {
    policy_data.recv_results.push_back(span<const uint8_t>(buf, len));
  }

  /// Makes the next dump return nothing.
  void push_empty_dump() { push_recv(done_buf, done_len); }

  /// Makes the next dump return two interfaces: lo (index 1) and eth0 (index
  /// 2).
  void push_default_links() { push_recv(links_buf, links_len); }

  /// Checks that we sent dump requests of the given types (in this order).
  void validate_requests(span<const uint16_t> types) {
    ASSERT_EQ(policy_data.sendto_calls.size(), types.size());
    size_t offset = 0;
    for (size_t i = 0; i < types.size(); ++i) {
      size_t len = types[i] == RTM_GETLINK
                       ? NLMSG_LENGTH(sizeof(struct ifinfomsg))
                       : NLMSG_LENGTH(sizeof(struct ifaddrmsg));
      ASSERT_EQ(get<0>(policy_data.sendto_calls[i]), FAKE_SOCKET);
      ASSERT_EQ(get<1>(policy_data.sendto_calls[i]), len);
      ASSERT_EQ(get<2>(policy_data.sendto_calls[i]), 0);
      ASSERT_LE(offset + len, policy_data.sendto_data.size());
      auto *nlh = reinterpret_cast<struct nlmsghdr *>(
          policy_data.sendto_data.data() + offset);
      ASSERT_EQ(nlh->nlmsg_len, static_cast<uint32_t>(len));
      ASSERT_EQ(nlh->nlmsg_type, types[i]);
      ASSERT_EQ(nlh->nlmsg_flags,
                static_cast<uint16_t>(NLM_F_REQUEST | NLM_F_DUMP));
      // The family is the first field of both ifinfomsg and ifaddrmsg.
      ASSERT_EQ(*static_cast<unsigned char *>(NLMSG_DATA(nlh)),
                static_cast<unsigned char>(AF_UNSPEC));
      offset += len;
    }
    ASSERT_EQ(offset, policy_data.sendto_data.size());
  }

  /// Checks that `addr` is an address of the given family (AF_INET or
  /// AF_INET6) with the given value.
  void check_inet_address(const struct sockaddr *addr, int family,
                          const char *expected) {
    ASSERT_NE(addr, static_cast<const struct sockaddr *>(nullptr));
    ASSERT_EQ(static_cast<int>(addr->sa_family), family);
    char buf[64];
    if (family == AF_INET) {
      ASSERT_TRUE(LIBC_NAMESPACE::net::ipv4_to_str(
          reinterpret_cast<const struct sockaddr_in *>(addr)->sin_addr, buf));
    } else {
      ASSERT_TRUE(LIBC_NAMESPACE::net::ipv6_to_str(
          reinterpret_cast<const struct sockaddr_in6 *>(addr)->sin6_addr, buf));
    }
    ASSERT_STREQ(buf, expected);
  }
};

} // namespace

FakeNetworkSyscallPolicyData LlvmLibcGetIfAddrsTest::policy_data;

TEST_F(LlvmLibcGetIfAddrsTest, SocketCreationFailure) {
  policy_data.socket_results.push_back(Error(EMFILE));

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), EMFILE);
  ASSERT_EQ(policy_data.close_calls.size(), size_t(0));
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, SendFailure) {
  policy_data.sendto_results.push_back(Error(ENOBUFS));

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), ENOBUFS);
  validate_requests(LINK_ONLY);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, RecvFailure) {
  policy_data.recv_results.push_back(Error(EINTR));

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), EINTR);
  validate_requests(LINK_ONLY);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, CloseFailure) {
  push_default_links();
  push_empty_dump();
  policy_data.close_results.push_back(Error(EIO));

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), EIO);
  validate_requests(LINK_AND_ADDR);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, NoInterfaces) {
  push_empty_dump();
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(*res, static_cast<struct ifaddrs *>(nullptr));
  validate_requests(LINK_AND_ADDR);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, SingleInterface) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  size_t len =
      build_link_packet(pkt_buf, 2, FLAGS_ETH, HW_TYPE_ETHER, AttrName{"eth0"},
                        AttrAddress{ETH0_ADDR}, AttrBroadcast{ETH_BROADCAST});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_recv(pkt_buf, len);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));

  ASSERT_STREQ(list->ifa_name, "eth0");
  ASSERT_EQ(list->ifa_flags, FLAGS_ETH);
  ASSERT_NE(list->ifa_addr, static_cast<struct sockaddr *>(nullptr));
  auto *ll = reinterpret_cast<struct sockaddr_ll *>(list->ifa_addr);
  ASSERT_EQ(ll->sll_family, static_cast<unsigned short>(AF_PACKET));
  ASSERT_EQ(ll->sll_ifindex, 2);
  ASSERT_EQ(ll->sll_hatype, HW_TYPE_ETHER);
  ASSERT_EQ(get_link_address(list->ifa_addr), as_string_view(ETH0_ADDR));
  ASSERT_EQ(list->ifa_netmask, static_cast<struct sockaddr *>(nullptr));
  ASSERT_NE(list->ifa_broadaddr, static_cast<struct sockaddr *>(nullptr));
  ASSERT_EQ(list->ifa_broadaddr->sa_family,
            static_cast<sa_family_t>(AF_PACKET));
  ASSERT_EQ(get_link_address(list->ifa_broadaddr),
            as_string_view(ETH_BROADCAST));
  ASSERT_EQ(list->ifa_data, static_cast<void *>(nullptr));
  ASSERT_EQ(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, MultipleInterfaces) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[2048];
  size_t len1 =
      build_link_packet(pkt_buf, 1, FLAGS_LO, HW_TYPE_LOOPBACK, AttrName{"lo"},
                        AttrAddress{LO_ADDR}, AttrBroadcast{LO_ADDR});
  len1 += build_link_packet(pkt_buf + len1, 2, FLAGS_ETH, HW_TYPE_ETHER,
                            AttrName{"eth0"}, AttrAddress{ETH0_ADDR},
                            AttrBroadcast{ETH_BROADCAST});
  // Interfaces without a hardware address (e.g. wireguard) don't get the
  // address attributes.
  size_t len2 = build_link_packet(pkt_buf + len1, 3, FLAGS_WG, HW_TYPE_NONE,
                                  AttrName{"wg0"});
  len2 += build_nlmsg_done_packet(pkt_buf + len1 + len2);
  push_recv(pkt_buf, len1);
  push_recv(pkt_buf + len1, len2);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;

  struct ifaddrs *ifa = list;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "lo");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_LO);
  ASSERT_NE(ifa->ifa_addr, static_cast<struct sockaddr *>(nullptr));
  ASSERT_EQ(get_link_address(ifa->ifa_addr), as_string_view(LO_ADDR));

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_ETH);
  ASSERT_NE(ifa->ifa_addr, static_cast<struct sockaddr *>(nullptr));
  ASSERT_EQ(get_link_address(ifa->ifa_addr), as_string_view(ETH0_ADDR));

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "wg0");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_WG);
  ASSERT_EQ(ifa->ifa_addr, static_cast<struct sockaddr *>(nullptr));
  ASSERT_EQ(ifa->ifa_broadaddr, static_cast<struct sockaddr *>(nullptr));

  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  ASSERT_EQ(policy_data.recv_calls.size(), size_t(3));
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, LongHardwareAddresses) {
  // SockAddrLL has room for up to MAX_ADDR_LEN (32) bytes (covering e.g.
  // 20-byte InfiniBand addresses), which doesn't fit into sockaddr_ll. Anything
  // longer is ignored.
  uint8_t max_addr[MAX_ADDR_LEN];
  uint8_t too_long_addr[MAX_ADDR_LEN + 1];
  for (size_t i = 0; i < sizeof(too_long_addr); ++i) {
    too_long_addr[i] = static_cast<uint8_t>(i);
    if (i < sizeof(max_addr))
      max_addr[i] = static_cast<uint8_t>(0x80 + i);
  }
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  size_t len = build_link_packet(pkt_buf, 4, FLAGS_ETH, HW_TYPE_INFINIBAND,
                                 AttrName{"ib0"}, AttrAddress{max_addr},
                                 AttrBroadcast{too_long_addr});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_recv(pkt_buf, len);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));

  ASSERT_STREQ(list->ifa_name, "ib0");
  ASSERT_NE(list->ifa_addr, static_cast<struct sockaddr *>(nullptr));
  auto *ll = reinterpret_cast<const SockAddrLL *>(list->ifa_addr);
  ASSERT_EQ(ll->sll_hatype, HW_TYPE_INFINIBAND);
  ASSERT_EQ(get_link_address(list->ifa_addr), as_string_view(max_addr));
  ASSERT_EQ(list->ifa_broadaddr, static_cast<struct sockaddr *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, InterfaceWithoutName) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  size_t len = build_link_packet(pkt_buf, 1, FLAGS_ETH, HW_TYPE_ETHER,
                                 AttrAddress{ETH0_ADDR});
  len += build_link_packet(pkt_buf + len, 2, FLAGS_ETH, HW_TYPE_ETHER,
                           AttrName{"eth1"});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_recv(pkt_buf, len);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(list->ifa_name, "eth1");
  ASSERT_EQ(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, TruncatedIfInfoMsgPacket) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  size_t len = build_generic_nlmsg_packet(pkt_buf, RTM_NEWLINK);
  len += build_link_packet(pkt_buf + len, 2, FLAGS_ETH, HW_TYPE_ETHER,
                           AttrName{"eth0"});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_recv(pkt_buf, len);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(list->ifa_name, "eth0");
  ASSERT_EQ(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, InterruptedLinkDump) {
  alignas(struct nlmsghdr) uint8_t pkt_buf1[1024];
  size_t len1 = build_link_packet(pkt_buf1, 2, FLAGS_ETH, HW_TYPE_ETHER,
                                  AttrName{"old0"});
  mark_interrupted(pkt_buf1);
  len1 += build_nlmsg_done_packet(pkt_buf1 + len1);
  alignas(struct nlmsghdr) uint8_t pkt_buf2[1024];
  size_t len2 = build_link_packet(pkt_buf2, 3, FLAGS_ETH, HW_TYPE_ETHER,
                                  AttrName{"new0"});
  len2 += build_nlmsg_done_packet(pkt_buf2 + len2);
  push_recv(pkt_buf1, len1);
  push_recv(pkt_buf2, len2);
  push_empty_dump();

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(list->ifa_name, "new0");
  ASSERT_EQ(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  // We don't bother with the address dump if the link dump was interrupted.
  const uint16_t requests[] = {RTM_GETLINK, RTM_GETLINK, RTM_GETADDR};
  validate_requests(requests);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, TooManyInterruptions) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  size_t len =
      build_link_packet(pkt_buf, 1, FLAGS_LO, HW_TYPE_LOOPBACK, AttrName{"lo"});
  mark_interrupted(pkt_buf);
  len += build_nlmsg_done_packet(pkt_buf + len);
  for (size_t i = 0; i < MAX_DUMP_ATTEMPTS; ++i)
    push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), EAGAIN);
  const uint16_t requests[] = {RTM_GETLINK, RTM_GETLINK, RTM_GETLINK};
  static_assert(sizeof(requests) / sizeof(requests[0]) == MAX_DUMP_ATTEMPTS);
  validate_requests(requests);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IPv4Addresses) {
  // For regular addresses, the kernel sends the same value in IFA_ADDRESS and
  // IFA_LOCAL.
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  // ip addr add 127.0.0.1/8 dev lo
  size_t len = build_addr_packet(
      pkt_buf, AF_INET, 8, 1, AttrIfaAddress{ipv4("127.0.0.1")},
      AttrIfaLocal{ipv4("127.0.0.1")}, AttrIfaLabel{"lo"});
  // ip addr add 192.168.1.5/24 brd + dev eth0
  len += build_addr_packet(
      pkt_buf + len, AF_INET, 24, 2, AttrIfaAddress{ipv4("192.168.1.5")},
      AttrIfaLocal{ipv4("192.168.1.5")},
      AttrIfaBroadcast{ipv4("192.168.1.255")}, AttrIfaLabel{"eth0"});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;

  // The interfaces come first.
  struct ifaddrs *ifa = list;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "lo");
  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0");

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "lo");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_LO);
  check_inet_address(ifa->ifa_addr, AF_INET, "127.0.0.1");
  check_inet_address(ifa->ifa_netmask, AF_INET, "255.0.0.0");
  // Like glibc, we report IFA_ADDRESS as the destination address, even though
  // this isn't a point-to-point link.
  check_inet_address(ifa->ifa_dstaddr, AF_INET, "127.0.0.1");
  ASSERT_EQ(ifa->ifa_data, static_cast<void *>(nullptr));

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_ETH);
  check_inet_address(ifa->ifa_addr, AF_INET, "192.168.1.5");
  check_inet_address(ifa->ifa_netmask, AF_INET, "255.255.255.0");
  check_inet_address(ifa->ifa_broadaddr, AF_INET, "192.168.1.255");

  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IPv4PointToPoint) {
  // On point-to-point links, IFA_ADDRESS is the address of the other end.
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  // ip addr add 10.0.0.1 peer 10.0.0.2/32 dev eth0
  size_t len = build_addr_packet(pkt_buf, AF_INET, 32, 2,
                                 AttrIfaAddress{ipv4("10.0.0.2")},
                                 AttrIfaLocal{ipv4("10.0.0.1")});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0");
  check_inet_address(ifa->ifa_addr, AF_INET, "10.0.0.1");
  check_inet_address(ifa->ifa_netmask, AF_INET, "255.255.255.255");
  check_inet_address(ifa->ifa_dstaddr, AF_INET, "10.0.0.2");
  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IPv4IfaIfuIgnoresFlags) {
  // ifa_ifu follows the attributes rather than IFF_BROADCAST/IFF_POINTOPOINT:
  // an IFF_BROADCAST link without IFA_BROADCAST gets its own address, and an
  // IFF_POINTOPOINT link with IFA_BROADCAST gets the broadcast address instead
  // of the peer.
  alignas(struct nlmsghdr) uint8_t links_buf[1024];
  // ip link add eth0 type dummy
  size_t links_len = build_link_packet(links_buf, 1, FLAGS_ETH, HW_TYPE_ETHER,
                                       AttrName{"eth0"});
  // ip link add wg0 type wireguard
  links_len += build_link_packet(links_buf + links_len, 2, FLAGS_WG,
                                 HW_TYPE_NONE, AttrName{"wg0"});
  links_len += build_nlmsg_done_packet(links_buf + links_len);

  alignas(struct nlmsghdr) uint8_t addr_buf[1024];
  // ip addr add 192.168.1.5/24 dev eth0
  size_t addr_len = build_addr_packet(addr_buf, AF_INET, 24, 1,
                                      AttrIfaAddress{ipv4("192.168.1.5")},
                                      AttrIfaLocal{ipv4("192.168.1.5")});
  // ip addr add 10.0.0.1 peer 10.0.0.2/24 brd + dev wg0
  addr_len += build_addr_packet(
      addr_buf + addr_len, AF_INET, 24, 2, AttrIfaAddress{ipv4("10.0.0.2")},
      AttrIfaLocal{ipv4("10.0.0.1")}, AttrIfaBroadcast{ipv4("10.0.0.255")});
  addr_len += build_nlmsg_done_packet(addr_buf + addr_len);
  push_recv(links_buf, links_len);
  push_recv(addr_buf, addr_len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  LIBC_NAMESPACE::cpp::scope_exit free_list(
      [&] { LIBC_NAMESPACE::freeifaddrs(list); });
  ASSERT_NE(list, nullptr);
  ASSERT_NE(list->ifa_next, nullptr);

  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  ASSERT_NE(ifa, nullptr);
  EXPECT_STREQ(ifa->ifa_name, "eth0");
  EXPECT_EQ(ifa->ifa_flags, FLAGS_ETH);
  check_inet_address(ifa->ifa_addr, AF_INET, "192.168.1.5");
  check_inet_address(ifa->ifa_broadaddr, AF_INET, "192.168.1.5");

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, nullptr);
  EXPECT_STREQ(ifa->ifa_name, "wg0");
  EXPECT_EQ(ifa->ifa_flags, FLAGS_WG);
  check_inet_address(ifa->ifa_addr, AF_INET, "10.0.0.1");
  check_inet_address(ifa->ifa_dstaddr, AF_INET, "10.0.0.255");

  ASSERT_EQ(ifa->ifa_next, nullptr);
  validate_requests(LINK_AND_ADDR);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IPv4Label) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  // ip addr add 10.1.0.1/16 label eth0:alias dev eth0
  size_t len = build_addr_packet(
      pkt_buf, AF_INET, 16, 2, AttrIfaAddress{ipv4("10.1.0.1")},
      AttrIfaLocal{ipv4("10.1.0.1")}, AttrIfaLabel{"eth0:alias"});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0:alias");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_ETH);
  check_inet_address(ifa->ifa_addr, AF_INET, "10.1.0.1");
  check_inet_address(ifa->ifa_netmask, AF_INET, "255.255.0.0");

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IPv6Addresses) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  // ip addr add 2001:db8::1/64 dev eth0
  size_t len = build_addr_packet(pkt_buf, AF_INET6, 64, 2,
                                 AttrIfaAddress{ipv6("2001:db8::1")});
  // ip addr add fe80::1/64 dev eth0
  len += build_addr_packet(pkt_buf + len, AF_INET6, 64, 2,
                           AttrIfaAddress{ipv6("fe80::1")});
  // For point-to-point addresses, the kernel sends IFA_LOCAL first.
  // ip addr add 2001:db8::2 peer 2001:db8::3/128 dev eth0
  len += build_addr_packet(pkt_buf + len, AF_INET6, 128, 2,
                           AttrIfaLocal{ipv6("2001:db8::2")},
                           AttrIfaAddress{ipv6("2001:db8::3")});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth0");
  ASSERT_EQ(ifa->ifa_flags, FLAGS_ETH);
  check_inet_address(ifa->ifa_addr, AF_INET6, "2001:db8::1");
  ASSERT_EQ(get_scope_id(ifa->ifa_addr), 0u);
  check_inet_address(ifa->ifa_netmask, AF_INET6, "ffff:ffff:ffff:ffff::");
  ASSERT_EQ(ifa->ifa_dstaddr, static_cast<struct sockaddr *>(nullptr));

  // Link-local addresses get the interface index as the scope.
  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  check_inet_address(ifa->ifa_addr, AF_INET6, "fe80::1");
  ASSERT_EQ(get_scope_id(ifa->ifa_addr), 2u);
  check_inet_address(ifa->ifa_netmask, AF_INET6, "ffff:ffff:ffff:ffff::");
  ASSERT_EQ(ifa->ifa_dstaddr, static_cast<struct sockaddr *>(nullptr));

  ifa = ifa->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  check_inet_address(ifa->ifa_addr, AF_INET6, "2001:db8::2");
  check_inet_address(ifa->ifa_netmask, AF_INET6,
                     "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff");
  check_inet_address(ifa->ifa_dstaddr, AF_INET6, "2001:db8::3");

  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, PrefixLengths) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[2048];
  size_t len = build_addr_packet(pkt_buf, AF_INET, 0, 2,
                                 AttrIfaAddress{ipv4("10.0.0.1")});
  len += build_addr_packet(pkt_buf + len, AF_INET, 7, 2,
                           AttrIfaAddress{ipv4("10.0.0.2")});
  // Prefix lengths which are too long get truncated.
  len += build_addr_packet(pkt_buf + len, AF_INET, 33, 2,
                           AttrIfaAddress{ipv4("10.0.0.3")});
  len += build_addr_packet(pkt_buf + len, AF_INET6, 127, 2,
                           AttrIfaAddress{ipv6("2001:db8::1")});
  len += build_addr_packet(pkt_buf + len, AF_INET6, 200, 2,
                           AttrIfaAddress{ipv6("2001:db8::2")});
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  const char *const expected_masks[] = {
      "0.0.0.0", "254.0.0.0", "255.255.255.255",
      "ffff:ffff:ffff:ffff:ffff:ffff:ffff:fffe",
      "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"};
  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  for (const char *mask : expected_masks) {
    ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
    check_inet_address(ifa->ifa_netmask, ifa->ifa_addr->sa_family, mask);
    ifa = ifa->ifa_next;
  }
  ASSERT_EQ(ifa, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, IgnoredAddresses) {
  alignas(struct nlmsghdr) uint8_t pkt_buf[1024];
  // Not an address family we know about.
  size_t len = build_addr_packet(pkt_buf, AF_NETLINK, 8, 2,
                                 AttrIfaAddress{ipv4("10.0.0.1")});
  // The address has the wrong size for the family.
  len += build_addr_packet(pkt_buf + len, AF_INET6, 8, 2,
                           AttrIfaAddress{ipv4("10.0.0.2")});
  // The message is too short.
  len += build_generic_nlmsg_packet(pkt_buf + len, RTM_NEWADDR);
  len += build_nlmsg_done_packet(pkt_buf + len);
  push_default_links();
  push_recv(pkt_buf, len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  // We only get the two interfaces.
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_EQ(list->ifa_next->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  validate_requests(LINK_AND_ADDR);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, AddressOfUnknownInterface) {
  // An interface (eth1) appears between the two dumps of the first attempt, so
  // the address dump contains an address we can't match to an interface.
  alignas(struct nlmsghdr) uint8_t addr_buf[1024];
  size_t addr_len = build_addr_packet(addr_buf, AF_INET, 24, 3,
                                      AttrIfaAddress{ipv4("10.0.0.1")});
  addr_len += build_nlmsg_done_packet(addr_buf + addr_len);
  alignas(struct nlmsghdr) uint8_t links_buf2[1024];
  size_t links_len2 = build_link_packet(links_buf2, 3, FLAGS_ETH, HW_TYPE_ETHER,
                                        AttrName{"eth1"});
  links_len2 += build_nlmsg_done_packet(links_buf2 + links_len2);
  push_default_links();
  push_recv(addr_buf, addr_len);
  push_recv(links_buf2, links_len2);
  push_recv(addr_buf, addr_len);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(list->ifa_name, "eth1");
  struct ifaddrs *ifa = list->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_STREQ(ifa->ifa_name, "eth1");
  check_inet_address(ifa->ifa_addr, AF_INET, "10.0.0.1");
  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  const uint16_t requests[] = {RTM_GETLINK, RTM_GETADDR, RTM_GETLINK,
                               RTM_GETADDR};
  validate_requests(requests);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, InterruptedAddressDump) {
  alignas(struct nlmsghdr) uint8_t addr_buf1[1024];
  size_t addr_len1 = build_addr_packet(addr_buf1, AF_INET, 24, 2,
                                       AttrIfaAddress{ipv4("10.0.0.1")});
  mark_interrupted(addr_buf1);
  addr_len1 += build_nlmsg_done_packet(addr_buf1 + addr_len1);
  alignas(struct nlmsghdr) uint8_t addr_buf2[1024];
  size_t addr_len2 = build_addr_packet(addr_buf2, AF_INET, 24, 2,
                                       AttrIfaAddress{ipv4("10.0.0.2")});
  addr_len2 += build_nlmsg_done_packet(addr_buf2 + addr_len2);
  push_default_links();
  push_recv(addr_buf1, addr_len1);
  push_default_links();
  push_recv(addr_buf2, addr_len2);

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_TRUE(res.has_value());
  struct ifaddrs *list = *res;
  ASSERT_NE(list, static_cast<struct ifaddrs *>(nullptr));
  ASSERT_NE(list->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  struct ifaddrs *ifa = list->ifa_next->ifa_next;
  ASSERT_NE(ifa, static_cast<struct ifaddrs *>(nullptr));
  check_inet_address(ifa->ifa_addr, AF_INET, "10.0.0.2");
  ASSERT_EQ(ifa->ifa_next, static_cast<struct ifaddrs *>(nullptr));

  const uint16_t requests[] = {RTM_GETLINK, RTM_GETADDR, RTM_GETLINK,
                               RTM_GETADDR};
  validate_requests(requests);
  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsSocketTest, AddressDumpFailure) {
  push_default_links();
  policy_data.recv_results.push_back(Error(ENOMEM));

  auto res = LIBC_NAMESPACE::net::getifaddrs<Policy>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), ENOMEM);
  validate_requests(LINK_AND_ADDR);
}

using LlvmLibcGetIfAddrsLiveTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcGetIfAddrsLiveTest, LiveOSIntegration) {
  struct ifaddrs *list = nullptr;
  ASSERT_THAT(LIBC_NAMESPACE::getifaddrs(&list), Succeeds(0));

  bool found_lo = false;
  for (struct ifaddrs *ifa = list; ifa; ifa = ifa->ifa_next) {
    ASSERT_NE(ifa->ifa_name, static_cast<char *>(nullptr));
    if (!ifa->ifa_addr)
      continue;
    sa_family_t family = ifa->ifa_addr->sa_family;
    if (family == AF_PACKET && string_view(ifa->ifa_name) == "lo")
      found_lo = true;
    // Don't assume that there are any IP addresses: in a new network
    // namespace, even the loopback interface has none. But if there are, they
    // should have a netmask.
    if (family == AF_INET || family == AF_INET6) {
      ASSERT_NE(ifa->ifa_netmask, static_cast<struct sockaddr *>(nullptr));
      ASSERT_EQ(ifa->ifa_netmask->sa_family, family);
    }
  }
  // Every network namespace has a loopback interface.
  ASSERT_TRUE(found_lo);

  LIBC_NAMESPACE::freeifaddrs(list);
}

TEST_F(LlvmLibcGetIfAddrsLiveTest, EntrypointFailure) {
  struct rlimit orig_limits;
  ASSERT_THAT(LIBC_NAMESPACE::getrlimit(RLIMIT_NOFILE, &orig_limits),
              Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit restore_limits([&] {
    EXPECT_THAT(LIBC_NAMESPACE::setrlimit(RLIMIT_NOFILE, &orig_limits),
                Succeeds(0));
  });

  struct rlimit zero_limits = {0, orig_limits.rlim_max};
  ASSERT_THAT(LIBC_NAMESPACE::setrlimit(RLIMIT_NOFILE, &zero_limits),
              Succeeds(0));

  struct ifaddrs sentinel = {};
  struct ifaddrs *list = &sentinel;
  ASSERT_THAT(LIBC_NAMESPACE::getifaddrs(&list), Fails(EMFILE));
  ASSERT_EQ(list, &sentinel);
}

TEST_F(LlvmLibcGetIfAddrsLiveTest, FreeNullptr) {
  LIBC_NAMESPACE::freeifaddrs(nullptr);
}

#if defined(LIBC_ADD_NULL_CHECKS)
TEST_F(LlvmLibcGetIfAddrsLiveTest, NullPtrDeath) {
  ASSERT_DEATH([]() { LIBC_NAMESPACE::getifaddrs(nullptr); }, WITH_SIGNAL(-1));
}
#endif // defined(LIBC_ADD_NULL_CHECKS)
