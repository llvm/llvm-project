//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal templatized implementation of getifaddrs for Linux.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_IFADDRS_LINUX_GETIFADDRS_IMPL_H
#define LLVM_LIBC_SRC_IFADDRS_LINUX_GETIFADDRS_IMPL_H

#include "hdr/errno_macros.h"
#include "hdr/net_if_macros.h"
#include "hdr/netinet_in_macros.h"
#include "hdr/offsetof_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/sys_socket_macros.h"
#include "hdr/types/sa_family_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/struct_ifaddrs.h"
#include "hdr/types/struct_sockaddr.h"
#include "hdr/types/struct_sockaddr_in.h"
#include "hdr/types/struct_sockaddr_in6.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/CPP/span.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/blockstore.h"
#include "src/__support/checked_ptr.h"
#include "src/__support/common.h"
#include "src/__support/error_or.h"
#include "src/__support/libc_assert.h"
#include "src/__support/math_extras.h"
#include "src/__support/net/linux/netlink.h"
#include "src/string/memory_utils/inline_memcpy.h"

#include <linux/if_addr.h>
#include <linux/if_link.h>
#include <linux/if_packet.h>
#include <linux/netdevice.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>

namespace LIBC_NAMESPACE_DECL {
namespace net {

namespace detail {

/// Like struct sockaddr_ll, but with room for the largest hardware address
/// supported by the kernel (MAX_ADDR_LEN = 32), rather than the eight bytes in
/// sockaddr_ll (e.g. InfiniBand addresses have 20).
struct __attribute__((may_alias)) SockAddrLL {
  sa_family_t sll_family;
  uint16_t sll_protocol;
  int sll_ifindex;
  unsigned short sll_hatype;
  unsigned char sll_pkttype;
  unsigned char sll_halen;
  unsigned char sll_addr[MAX_ADDR_LEN];
};
static_assert(offsetof(SockAddrLL, sll_family) ==
              offsetof(struct sockaddr_ll, sll_family));
static_assert(offsetof(SockAddrLL, sll_ifindex) ==
              offsetof(struct sockaddr_ll, sll_ifindex));
static_assert(offsetof(SockAddrLL, sll_hatype) ==
              offsetof(struct sockaddr_ll, sll_hatype));
static_assert(offsetof(SockAddrLL, sll_halen) ==
              offsetof(struct sockaddr_ll, sll_halen));
static_assert(offsetof(SockAddrLL, sll_addr) ==
              offsetof(struct sockaddr_ll, sll_addr));

/// Storage for the addresses we return.
union SockAddrStorage {
  struct sockaddr sa;
  SockAddrLL ll;
  struct sockaddr_in in;
  struct sockaddr_in6 in6;
};

/// The data of a single element of the list. Addresses with sa_family ==
/// AF_UNSPEC are not present.
struct IfAddrsEntry {
  unsigned int index;
  unsigned int flags;
  SockAddrStorage addr;
  SockAddrStorage netmask;
  SockAddrStorage ifu; // The broadcast or point-to-point destination address.
  char name[IF_NAMESIZE];
};

using IfAddrsStore = BlockStore<IfAddrsEntry, 4>;

/// A single element of the list we return. The pointers in `ifa` point into
/// `entry`. `ifa` must be the first member so `&nodes[0].ifa` points to the
/// start of the uint8_t[] buffer freed by freeifaddrs.
struct IfAddrsNode {
  struct ifaddrs ifa;
  IfAddrsEntry entry;
};
static_assert(offsetof(IfAddrsNode, ifa) == 0);
static_assert(alignof(IfAddrsNode) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);

/// Stores the hardware address from an IFLA_ADDRESS or IFLA_BROADCAST
/// attribute in `dst`, unless it is too long.
LIBC_INLINE void set_link_address(SockAddrStorage &dst,
                                  const struct ifinfomsg &ifm,
                                  cpp::span<const uint8_t> addr) {
  if (addr.size() > sizeof(dst.ll.sll_addr))
    return;
  dst.ll = {};
  dst.ll.sll_family = AF_PACKET;
  dst.ll.sll_ifindex = ifm.ifi_index;
  dst.ll.sll_hatype = ifm.ifi_type;
  dst.ll.sll_halen = static_cast<unsigned char>(addr.size());
  if (!addr.empty())
    inline_memcpy(dst.ll.sll_addr, addr.data(), addr.size());
}

/// Adds an (AF_PACKET) entry for the interface described by an RTM_NEWLINK
/// message.
LIBC_INLINE ErrorOr<void> add_link(struct nlmsghdr &nh, IfAddrsStore &store) {
  auto *ifm = get_nlmsg_header<struct ifinfomsg>(nh);
  if (!ifm)
    return {};

  IfAddrsEntry entry = {};
  entry.index = static_cast<unsigned int>(ifm->ifi_index);
  entry.flags = ifm->ifi_flags;
  bool has_name = false;
  for_each_rtattr(IFLA_RTA(ifm), IFLA_PAYLOAD(&nh),
                  [&](unsigned short type, cpp::span<const uint8_t> payload) {
                    switch (type) {
                    case IFLA_IFNAME: {
                      cpp::string_view name = parse_ifname(payload);
                      inline_memcpy(entry.name, name.data(), name.size());
                      entry.name[name.size()] = '\0';
                      has_name = true;
                      break;
                    }
                    case IFLA_ADDRESS:
                      set_link_address(entry.addr, *ifm, payload);
                      break;
                    case IFLA_BROADCAST:
                      set_link_address(entry.ifu, *ifm, payload);
                      break;
                    }
                  });
  // The kernel always sends the name, but if it didn't, we would have nothing
  // to put into ifa_name.
  if (!has_name)
    return {};

  if (!store.push_back(entry))
    return Error(ENOMEM);
  return {};
}

/// Stores an IPv4 or IPv6 address from an IFA_* attribute in `dst`, unless
/// its size doesn't match the address family.
LIBC_INLINE void set_inet_address(SockAddrStorage &dst,
                                  const struct ifaddrmsg &ifam,
                                  cpp::span<const uint8_t> addr) {
  if (ifam.ifa_family == AF_INET) {
    if (addr.size() != sizeof(dst.in.sin_addr))
      return;
    dst.in = {};
    dst.in.sin_family = AF_INET;
    inline_memcpy(&dst.in.sin_addr, addr.data(), addr.size());
    return;
  }

  LIBC_ASSERT(ifam.ifa_family == AF_INET6);
  if (addr.size() != sizeof(dst.in6.sin6_addr))
    return;
  dst.in6 = {};
  dst.in6.sin6_family = AF_INET6;
  inline_memcpy(&dst.in6.sin6_addr, addr.data(), addr.size());
  // Link-local addresses are only unique within a link, so they're only
  // usable together with the interface index.
  if (IN6_IS_ADDR_LINKLOCAL(&dst.in6.sin6_addr) ||
      IN6_IS_ADDR_MC_LINKLOCAL(&dst.in6.sin6_addr))
    dst.in6.sin6_scope_id = ifam.ifa_index;
}

/// Stores the netmask corresponding to the prefix length of the address in
/// `dst`.
LIBC_INLINE void set_netmask(SockAddrStorage &dst,
                             const struct ifaddrmsg &ifam) {
  LIBC_ASSERT(ifam.ifa_family == AF_INET || ifam.ifa_family == AF_INET6);
  uint8_t mask[16] = {};
  size_t size = ifam.ifa_family == AF_INET ? 4 : 16;
  size_t prefixlen = ifam.ifa_prefixlen;
  if (prefixlen > size * 8)
    prefixlen = size * 8;
  for (size_t i = 0; i < prefixlen / 8; ++i)
    mask[i] = 0xff;
  if (prefixlen % 8 != 0)
    mask[prefixlen / 8] = static_cast<uint8_t>(0xff << (8 - prefixlen % 8));
  set_inet_address(dst, ifam, {mask, size});
}

/// Returns the entry of the interface with the given index, or nullptr if
/// there isn't one. The interface entries come first in the store, so we only
/// need to look at the first `num_links` entries.
LIBC_INLINE const IfAddrsEntry *find_link(IfAddrsStore &store, size_t num_links,
                                          unsigned int index) {
  size_t i = 0;
  for (const IfAddrsEntry &entry : store) {
    if (i++ == num_links)
      break;
    if (entry.index == index)
      return &entry;
  }
  return nullptr;
}

/// Adds an (AF_INET or AF_INET6) entry for the address described by an
/// RTM_NEWADDR message. The entry gets its name and flags from the interface it
/// belongs to. If we don't know about the interface, we set `consistent` to
/// false.
LIBC_INLINE ErrorOr<void> add_address(struct nlmsghdr &nh, IfAddrsStore &store,
                                      size_t num_links, bool &consistent) {
  // We'll discard this dump and retry, but dump() must still drain to
  // NLMSG_DONE.
  if (!consistent)
    return {};

  auto *ifam = get_nlmsg_header<struct ifaddrmsg>(nh);
  if (!ifam || (ifam->ifa_family != AF_INET && ifam->ifa_family != AF_INET6))
    return {};

  const IfAddrsEntry *link = find_link(store, num_links, ifam->ifa_index);
  if (!link) {
    // The interface must have appeared after we got the list of interfaces.
    consistent = false;
    return {};
  }

  IfAddrsEntry entry = {};
  entry.index = ifam->ifa_index;
  entry.flags = link->flags;
  inline_memcpy(entry.name, link->name, sizeof(entry.name));

  SockAddrStorage address = {};
  for_each_rtattr(IFA_RTA(ifam), IFA_PAYLOAD(&nh),
                  [&](unsigned short type, cpp::span<const uint8_t> payload) {
                    switch (type) {
                    case IFA_ADDRESS:
                      set_inet_address(address, *ifam, payload);
                      break;
                    case IFA_LOCAL:
                      set_inet_address(entry.addr, *ifam, payload);
                      break;
                    case IFA_BROADCAST:
                      set_inet_address(entry.ifu, *ifam, payload);
                      break;
                    case IFA_LABEL: {
                      // An IPv4 address can have a label (e.g. "eth0:1"), which
                      // we use instead of the interface name.
                      cpp::string_view label = parse_ifname(payload);
                      inline_memcpy(entry.name, label.data(), label.size());
                      entry.name[label.size()] = '\0';
                      break;
                    }
                    }
                  });

  // For peer/point-to-point addresses, IFA_LOCAL is the local address and
  // IFA_ADDRESS is the address of the other end. Otherwise, IFA_LOCAL is either
  // missing or the same as IFA_ADDRESS. Like other implementations, we leave
  // ifa_flags unchanged and populate ifa_ifu purely from the attributes
  // (without checking IFF_BROADCAST or IFF_POINTOPOINT): IFA_BROADCAST wins if
  // present, otherwise IFA_ADDRESS is reported whenever IFA_LOCAL is also
  // present. In particular, an IFF_BROADCAST interface without IFA_BROADCAST
  // gets its own address (or peer) in ifa_ifu, and an IFF_POINTOPOINT interface
  // with IFA_BROADCAST gets the broadcast address rather than the peer.
  if (entry.addr.sa.sa_family == AF_UNSPEC) {
    if (address.sa.sa_family == AF_UNSPEC)
      return {};
    entry.addr = address;
  } else if (entry.ifu.sa.sa_family == AF_UNSPEC) {
    entry.ifu = address;
  }
  set_netmask(entry.netmask, *ifam);

  if (!store.push_back(entry))
    return Error(ENOMEM);
  return {};
}

LIBC_INLINE size_t count_entries(IfAddrsStore &store) {
  size_t count = 0;
  for ([[maybe_unused]] const IfAddrsEntry &entry : store)
    ++count;
  return count;
}

LIBC_INLINE struct sockaddr *get_sockaddr(SockAddrStorage &addr) {
  return addr.sa.sa_family == AF_UNSPEC ? nullptr : &addr.sa;
}

/// Copies the entries into a single allocation, which freeifaddrs can free
/// with a single delete[].
LIBC_INLINE ErrorOr<struct ifaddrs *> build_ifaddrs_list(IfAddrsStore &store) {
  size_t count = count_entries(store);
  if (count == 0)
    return nullptr;

  size_t alloc_size;
  if (mul_overflow(count, sizeof(IfAddrsNode), alloc_size))
    return Error(ENOMEM);

  // Allocate as uint8_t[] rather than IfAddrsNode[] to match the
  // delete[] reinterpret_cast<uint8_t *>(ifa) in freeifaddrs.
  CheckedPtr<uint8_t[]> buffer =
      make_unique_for_overwrite<uint8_t[]>(alloc_size);
  if (!buffer)
    return Error(ENOMEM);

  uint8_t *raw_nodes = buffer.get();
  IfAddrsNode *prev_node = nullptr;
  for (const IfAddrsEntry &entry : store) {
    auto *node = ::new (raw_nodes) IfAddrsNode;
    raw_nodes += sizeof(IfAddrsNode);

    if (prev_node)
      prev_node->ifa.ifa_next = &node->ifa;
    prev_node = node;

    node->entry = entry;
    node->ifa.ifa_next = nullptr;
    node->ifa.ifa_name = node->entry.name;
    node->ifa.ifa_flags = entry.flags;
    node->ifa.ifa_addr = get_sockaddr(node->entry.addr);
    node->ifa.ifa_netmask = get_sockaddr(node->entry.netmask);
    node->ifa.ifa_broadaddr = get_sockaddr(node->entry.ifu);
    node->ifa.ifa_data = nullptr;
  }
  return reinterpret_cast<struct ifaddrs *>(buffer.release());
}

} // namespace detail

template <typename Policy> LIBC_INLINE ErrorOr<struct ifaddrs *> getifaddrs() {
  NetlinkSocket<Policy> sock;
  if (ErrorOr<void> res = sock.open(); !res.has_value())
    return Error(res.error());

  // If the data changes while the kernel is sending it to us, the result may
  // be inconsistent. In that case, we throw it away and try again.
  for (size_t attempt = 0; attempt < MAX_DUMP_ATTEMPTS; ++attempt) {
    detail::IfAddrsStore store;
    cpp::scope_exit destroy_store(
        [&store]() { detail::IfAddrsStore::destroy(&store); });

    ErrorOr<DumpResult> res = sock.dump(
        RTM_GETLINK, ifinfomsg{}, RTM_NEWLINK,
        [&store](struct nlmsghdr &nh) { return detail::add_link(nh, store); });
    if (!res.has_value())
      return Error(res.error());
    if (*res == DumpResult::Interrupted)
      continue;

    size_t num_links = detail::count_entries(store);
    bool consistent = true;
    res = sock.dump(
        RTM_GETADDR, ifaddrmsg{}, RTM_NEWADDR, [&](struct nlmsghdr &nh) {
          return detail::add_address(nh, store, num_links, consistent);
        });
    if (!res.has_value())
      return Error(res.error());
    if (*res == DumpResult::Interrupted || !consistent)
      continue;

    if (ErrorOr<void> close_res = sock.close(); !close_res.has_value())
      return Error(close_res.error());
    return detail::build_ifaddrs_list(store);
  }
  return Error(EAGAIN);
}

} // namespace net
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_IFADDRS_LINUX_GETIFADDRS_IMPL_H
