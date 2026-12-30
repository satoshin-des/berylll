# frozen_string_literal: true

require_relative "berylll/version"
require_relative "berylll/basis"
require_relative "berylll/gso"
require_relative "berylll/lll"
require_relative "berylll/deep_lll"
require_relative "berylll/lagrange"

module Berylll
  class Error < StandardError; end
  # Your code goes here...
  
  def self.basis(rows)
    Basis.new(rows)
  end

  def self.gso(basis)
    GSO.new(basis)
  end

  def self.lll(basis, gso, delta = 0.99)
    LLL.new(basis, gso, delta)
  end

  def self.deep_lll(basis, gso, delta = 0.99)
    DeepLLL.new(basis, gso, delta)
  end

  def self.lagrange(basis)
    Lagrange.new(basis)
  end
end
